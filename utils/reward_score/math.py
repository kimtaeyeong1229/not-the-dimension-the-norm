
import re
from typing import Optional, Tuple

_SOLUTION_CLIP_CHARS = 500

def normalize_answer(answer: str) -> str:
    if answer is None:
        return ""
    answer = answer.strip()
    answer = re.sub(r'\s+', ' ', answer)
    return answer

def simplify_latex(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "")
    s = s.replace("\\!", "")
    s = s.replace("\\;", "")
    s = s.replace("\\:", "")
    s = s.replace("\\ ", " ")
    s = s.replace("\\quad", " ")
    s = s.replace("\\qquad", " ")
    s = s.replace("\\text{", "{")
    s = s.replace("\\mathrm{", "{")
    s = s.replace("\\mathbf{", "{")
    s = s.replace("\\textbf{", "{")
    s = s.replace("\\dfrac", "\\frac")
    s = s.replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "^\\circ")
    s = s.replace("°", "^\\circ")
    s = re.sub(r'(\d),(\d{3})', r'\1\2', s)
    s = re.sub(r'(\d),(\d{3})', r'\1\2', s)
    s = re.sub(r'(\d),(\d{3})', r'\1\2', s)
    s = re.sub(r'\s+', ' ', s)
    s = s.strip()
    return s

def try_numeric_comparison(answer: str, truth: str) -> bool:
    try:
        def parse_fraction(s):
            s = s.strip()
            frac_match = re.match(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', s)
            if frac_match:
                num = float(frac_match.group(1))
                denom = float(frac_match.group(2))
                return num / denom
            return float(s)
        
        ans_val = parse_fraction(answer)
        truth_val = parse_fraction(truth)
        return abs(ans_val - truth_val) < 1e-9
    except (ValueError, ZeroDivisionError):
        return False

def normalize_for_comparison(s: str) -> str:
    if not s:
        return ""
    s = simplify_latex(s)
    s = s.replace(" ", "")
    if not re.search(r'[\\{}^_]', s):
        s = s.lower()
    return s

def try_coordinate_comparison(answer: str, truth: str) -> bool:
    def extract_coords(s):
        s = s.replace(" ", "")
        numbers = re.findall(r'-?\d+\.?\d*', s)
        return [float(n) for n in numbers] if numbers else None
    
    ans_coords = extract_coords(answer)
    truth_coords = extract_coords(truth)
    
    if ans_coords and truth_coords and len(ans_coords) == len(truth_coords):
        return all(abs(a - t) < 1e-9 for a, t in zip(ans_coords, truth_coords))
    return False

def extract_solution(solution_str: str, method: str = "strict") -> Optional[str]:
    assert method in ["strict", "flexible"]
    
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]
    
    if method == "strict":
        def extract_boxed_content(s):
            results = []
            i = 0
            while i < len(s):
                if s[i:].startswith('\\boxed{'):
                    start = i + 7
                    depth = 1
                    j = start
                    while j < len(s) and depth > 0:
                        if s[j] == '{':
                            depth += 1
                        elif s[j] == '}':
                            depth -= 1
                        j += 1
                    if depth == 0:
                        results.append(s[start:j-1])
                    i = j
                else:
                    i += 1
            return results
        
        matches = extract_boxed_content(solution_str)
        if matches:
            return matches[-1]
        
        boxed_pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
        matches = re.findall(boxed_pattern, solution_str)
        if matches:
            return matches[-1]
        
        simple_pattern = r'\\boxed\{([^}]+)\}'
        matches = re.findall(simple_pattern, solution_str)
        if matches:
            return matches[-1]
        
        return None
        
    elif method == "flexible":
        answer = extract_solution(solution_str, method="strict")
        if answer is not None:
            return answer
        
        inline_math_patterns = [
            r'is\s+\\\(([^)]+)\\\)\.?\s*$',
            r'is\s+\$([^$]+)\$\.?\s*$',
            r'=\s*\\\(([^)]+)\\\)\.?\s*$',
            r'=\s*\$([^$]+)\$\.?\s*$',
        ]
        
        for pattern in inline_math_patterns:
            matches = re.findall(pattern, solution_str, re.IGNORECASE | re.MULTILINE)
            if matches:
                return matches[-1].strip()
        
        patterns = [
            r'answer\s+is\s*[:\s]*\**\\\(([^)]+)\\\)\**',
            r'answer\s+is\s*[:\s]*\**\$([^$]+)\$\**',
            r'answer\s+is\s*[:\s]*\**([^\n.*]+)\**',
            r'(?:therefore|thus|hence|so)\s*,?\s*(?:the\s+)?(?:answer\s+is\s*)?[:\s]*\**([^\n.*]+)\**',
            r'(?:final\s+)?answer[:\s]+\**([^\n.*]+)\**',
            r'=\s*([^\n=]+)$',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, solution_str, re.IGNORECASE)
            if matches:
                return matches[-1].strip()
        
        return None

def compute_score(solution_str: str, ground_truth: str, method: str = "strict", 
                  format_score: float = 0.0, score: float = 1.0) -> float:
    answer = extract_solution(solution_str, method=method)
    if answer is None:
        return 0.0
    
    norm_answer = normalize_answer(answer)
    norm_truth = normalize_answer(ground_truth)
    
    if norm_answer == norm_truth:
        return score
    
    if norm_answer.replace(" ", "") == norm_truth.replace(" ", ""):
        return score
    
    simp_answer = simplify_latex(norm_answer)
    simp_truth = simplify_latex(norm_truth)
    
    if simp_answer == simp_truth:
        return score
    
    if simp_answer.replace(" ", "") == simp_truth.replace(" ", ""):
        return score
    
    final_answer = normalize_for_comparison(norm_answer)
    final_truth = normalize_for_comparison(norm_truth)
    
    if final_answer == final_truth:
        return score
    
    if try_numeric_comparison(simp_answer, simp_truth):
        return score
    
    if try_coordinate_comparison(simp_answer, simp_truth):
        return score
    
    return format_score

def compute_score_with_debug(solution_str: str, ground_truth: str, method: str = "strict") -> Tuple[float, dict]:
    answer = extract_solution(solution_str, method=method)
    
    debug_info = {
        "method": method,
        "extracted": answer,
        "ground_truth": ground_truth,
        "match_type": None,
    }
    
    if answer is None:
        debug_info["match_type"] = "extraction_failed"
        return 0.0, debug_info
    
    norm_answer = normalize_answer(answer)
    norm_truth = normalize_answer(ground_truth)
    debug_info["normalized_answer"] = norm_answer
    debug_info["normalized_truth"] = norm_truth
    
    if norm_answer == norm_truth:
        debug_info["match_type"] = "exact_match"
        return 1.0, debug_info
    
    if norm_answer.replace(" ", "") == norm_truth.replace(" ", ""):
        debug_info["match_type"] = "no_space_match"
        return 1.0, debug_info
    
    simp_answer = simplify_latex(norm_answer)
    simp_truth = simplify_latex(norm_truth)
    debug_info["simplified_answer"] = simp_answer
    debug_info["simplified_truth"] = simp_truth
    
    if simp_answer == simp_truth:
        debug_info["match_type"] = "latex_simplified_match"
        return 1.0, debug_info
    
    if simp_answer.replace(" ", "") == simp_truth.replace(" ", ""):
        debug_info["match_type"] = "latex_no_space_match"
        return 1.0, debug_info
    
    final_answer = normalize_for_comparison(norm_answer)
    final_truth = normalize_for_comparison(norm_truth)
    debug_info["final_answer"] = final_answer
    debug_info["final_truth"] = final_truth
    
    if final_answer == final_truth:
        debug_info["match_type"] = "fully_normalized_match"
        return 1.0, debug_info
    
    if try_numeric_comparison(simp_answer, simp_truth):
        debug_info["match_type"] = "numeric_match"
        return 1.0, debug_info
    
    if try_coordinate_comparison(simp_answer, simp_truth):
        debug_info["match_type"] = "coordinate_match"
        return 1.0, debug_info
    
    debug_info["match_type"] = "no_match"
    return 0.0, debug_info
