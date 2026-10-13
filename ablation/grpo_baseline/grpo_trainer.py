
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

@dataclass
class GRPOConfig:
    group_size: int = 4
    clip_eps: float = 0.2
    inner_epochs: int = 1
    lr: float = 1e-4
    num_epochs: int = 3
    batch_size: int = 64
    sample_temperature: float = 1.0
    sample_top_p: float = 0.95
    max_new_tokens: int = 1024
    max_prompt_len: int = 512
    seed: int = 42
    device: str = "cuda"
    adv_eps: float = 1e-8
    grad_clip: float = 1.0
    kl_beta: float = 0.0

class TinyLoRAGRPOTrainer:

    def __init__(self, tinylora_model, tokenizer, handler, config: GRPOConfig):
        self.model = tinylora_model
        self.tokenizer = tokenizer
        self.handler = handler
        self.config = config

        params = list(tinylora_model.v_params.values())
        for p in params:
            p.requires_grad_(True)
        self.optimizer = torch.optim.Adam(params, lr=config.lr)
        self._v_param_list = params

    @torch.no_grad()
    def rollout(self, prompts: List[Dict]) -> List[Dict]:
        cfg = self.config
        rollouts: List[Dict] = []
        self.model.eval()
        eos_id = self.tokenizer.eos_token_id

        for sample in prompts:
            messages = sample["messages"]
            gt = sample["ground_truth"]

            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            prompt_inputs = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_prompt_len,
            )
            prompt_ids = prompt_inputs["input_ids"].to(cfg.device)
            attn = prompt_inputs["attention_mask"].to(cfg.device)
            prompt_len = prompt_ids.shape[1]

            full_ids = self.model.generate(
                input_ids=prompt_ids,
                attention_mask=attn,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                temperature=cfg.sample_temperature,
                top_p=cfg.sample_top_p,
                num_return_sequences=cfg.group_size,
                pad_token_id=eos_id,
            )
            new_len = full_ids.shape[1] - prompt_len
            if new_len <= 0:
                continue

            logits = self.model(full_ids).logits
            response_logits = logits[
                :, prompt_len - 1 : prompt_len - 1 + new_len, :
            ]
            log_probs_resp = F.log_softmax(
                response_logits / cfg.sample_temperature, dim=-1,
            )
            response_ids_full = full_ids[:, prompt_len:]
            old_logprobs_full = log_probs_resp.gather(
                2, response_ids_full.unsqueeze(-1),
            ).squeeze(-1)
            del logits, response_logits, log_probs_resp

            ref_logprobs_full = None
            if cfg.kl_beta > 0:
                vp = self.model.v_params
                saved_v = {k: p.detach().clone() for k, p in vp.items()}
                for p in vp.values():
                    p.zero_()
                try:
                    ref_logits = self.model(full_ids).logits
                    ref_resp = ref_logits[
                        :, prompt_len - 1 : prompt_len - 1 + new_len, :
                    ]
                    ref_lp = F.log_softmax(
                        ref_resp / cfg.sample_temperature, dim=-1,
                    )
                    ref_logprobs_full = ref_lp.gather(
                        2, response_ids_full.unsqueeze(-1),
                    ).squeeze(-1)
                    del ref_logits, ref_resp, ref_lp
                finally:
                    for k, p in vp.items():
                        p.copy_(saved_v[k])

            for g in range(cfg.group_size):
                response_ids = response_ids_full[g]
                if response_ids.numel() == 0:
                    continue

                eos_positions = (response_ids == eos_id).nonzero(as_tuple=True)[0]
                if eos_positions.numel() > 0:
                    cut = int(eos_positions[0].item()) + 1
                    response_ids_t = response_ids[:cut]
                else:
                    response_ids_t = response_ids

                response_text = self.tokenizer.decode(
                    response_ids_t, skip_special_tokens=True,
                )
                reward = float(self.handler.compute_reward(response_text, gt))

                old_logprobs = old_logprobs_full[
                    g, : response_ids_t.shape[0]
                ].detach()

                rollout_item = {
                    "prompt_ids": prompt_ids[0].detach().cpu(),
                    "response_ids": response_ids_t.detach().cpu(),
                    "reward": reward,
                    "old_logprobs": old_logprobs.detach().cpu(),
                    "response_text": response_text,
                }
                if ref_logprobs_full is not None:
                    rollout_item["ref_logprobs"] = ref_logprobs_full[
                        g, : response_ids_t.shape[0]
                    ].detach().cpu()
                rollouts.append(rollout_item)
        return rollouts

    def compute_advantages(self, rollouts: List[Dict]) -> np.ndarray:
        G = self.config.group_size
        eps = self.config.adv_eps
        rewards = np.array([r["reward"] for r in rollouts], dtype=np.float64)
        if len(rewards) % G != 0:
            mu = rewards.mean()
            std = rewards.std()
            adv = (rewards - mu) / (std + eps)
        else:
            grouped = rewards.reshape(-1, G)
            mu = grouped.mean(axis=1, keepdims=True)
            std = grouped.std(axis=1, keepdims=True)
            adv = ((grouped - mu) / (std + eps)).flatten()
        for r, a in zip(rollouts, adv):
            r["advantage"] = float(a)
        return adv

    def update_step(self, rollouts: List[Dict]) -> Dict:
        cfg = self.config
        self.model.train()
        self.optimizer.zero_grad()

        total_loss = 0.0
        total_ratio = 0.0
        total_kl = 0.0
        total_ref_kl = 0.0
        n = 0

        for r in rollouts:
            prompt_ids = r["prompt_ids"].to(cfg.device)
            response_ids = r["response_ids"].to(cfg.device)
            old_logprobs = r["old_logprobs"].to(cfg.device)
            advantage = r["advantage"]
            if response_ids.numel() == 0:
                continue

            full_ids = torch.cat([prompt_ids, response_ids], dim=0).unsqueeze(0)
            outputs = self.model(full_ids)
            logits = outputs.logits[0]

            prompt_len = prompt_ids.shape[0]
            response_logits = logits[
                prompt_len - 1 : prompt_len - 1 + response_ids.shape[0]
            ]
            log_probs = F.log_softmax(
                response_logits / cfg.sample_temperature, dim=-1,
            )
            new_logprobs = log_probs.gather(
                1, response_ids.unsqueeze(-1),
            ).squeeze(-1)

            ratio = (new_logprobs - old_logprobs).exp()
            adv_t = torch.tensor(
                advantage, device=cfg.device, dtype=ratio.dtype,
            )

            surr1 = ratio * adv_t
            surr2 = torch.clamp(
                ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps,
            ) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()

            loss = policy_loss
            ref_kl_val = 0.0
            if cfg.kl_beta > 0 and "ref_logprobs" in r:
                ref_logprobs = r["ref_logprobs"].to(cfg.device)
                log_ratio = ref_logprobs - new_logprobs
                kl_ref = (log_ratio.exp() - log_ratio - 1.0).mean()
                loss = policy_loss + cfg.kl_beta * kl_ref
                ref_kl_val = float(kl_ref.detach())

            loss.backward()

            total_loss += float(loss.detach())
            total_ratio += float(ratio.mean().detach())
            total_kl += float((new_logprobs - old_logprobs).mean().detach())
            total_ref_kl += ref_kl_val
            n += 1

        if n == 0:
            return {"loss": 0.0, "ratio_mean": 1.0, "approx_kl": 0.0,
                    "ref_kl": 0.0, "n": 0}

        for p in self._v_param_list:
            if p.grad is not None:
                p.grad.div_(n)

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self._v_param_list, cfg.grad_clip)

        self.optimizer.step()

        return {
            "loss": total_loss / n,
            "ratio_mean": total_ratio / n,
            "approx_kl": total_kl / n,
            "ref_kl": total_ref_kl / n,
            "n": n,
        }

    def train(self, train_data, num_epochs=None, batch_size=None, verbose=True):
        cfg = self.config
        num_epochs = num_epochs if num_epochs is not None else cfg.num_epochs
        batch_size = batch_size if batch_size is not None else cfg.batch_size

        rng = np.random.default_rng(cfg.seed)
        history = []

        for epoch in range(num_epochs):
            indices = rng.permutation(len(train_data)).tolist()
            epoch_rewards = []
            epoch_losses = []
            epoch_ratios = []

            num_batches = (len(indices) + batch_size - 1) // batch_size
            for bi, batch_start in enumerate(range(0, len(indices), batch_size)):
                batch_idx = indices[batch_start : batch_start + batch_size]
                batch = [train_data[i] for i in batch_idx]

                rollouts = self.rollout(batch)
                if not rollouts:
                    continue
                self.compute_advantages(rollouts)

                last_stats = {"loss": 0.0, "ratio_mean": 1.0,
                              "approx_kl": 0.0, "ref_kl": 0.0, "n": 0}
                for _ in range(cfg.inner_epochs):
                    last_stats = self.update_step(rollouts)

                batch_rewards = [r["reward"] for r in rollouts]
                epoch_rewards.extend(batch_rewards)
                epoch_losses.append(last_stats["loss"])
                epoch_ratios.append(last_stats["ratio_mean"])

                if verbose:
                    print(
                        f"  ep {epoch+1}/{num_epochs} "
                        f"batch {bi+1}/{num_batches}: "
                        f"reward={np.mean(batch_rewards):.4f} "
                        f"loss={last_stats['loss']:.4f} "
                        f"ratio={last_stats['ratio_mean']:.4f} "
                        f"kl={last_stats['approx_kl']:.4f} "
                        f"ref_kl={last_stats.get('ref_kl', 0.0):.4f}",
                        flush=True,
                    )

            history.append({
                "epoch": epoch + 1,
                "mean_reward": (
                    float(np.mean(epoch_rewards)) if epoch_rewards else 0.0
                ),
                "mean_loss": (
                    float(np.mean(epoch_losses)) if epoch_losses else 0.0
                ),
                "mean_ratio": (
                    float(np.mean(epoch_ratios)) if epoch_ratios else 1.0
                ),
            })
            if verbose:
                print(
                    f"Epoch {epoch+1} done: "
                    f"mean_reward={history[-1]['mean_reward']:.4f}",
                    flush=True,
                )

        return history
