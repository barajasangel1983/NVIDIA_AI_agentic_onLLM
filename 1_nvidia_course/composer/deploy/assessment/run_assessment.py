"""Assessment utilities for trace evaluation and visualization."""

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia import ChatNVIDIA
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
import codecs
import json
import re

# =============================================================================
#                              Constants & Helpers
# =============================================================================

DEFAULT_MODEL_SPECS = {"base_url": "http://llm_client:9000/v1", "model": "meta/llama-3.1-8b-instruct"}

# ANSI colors
red   = lambda s: f"\033[91m{s}\033[0m"
green = lambda s: f"\033[92m{s}\033[0m"
blue  = lambda s: f"\033[34m{s}\033[0m"
purp  = lambda s: f"\033[35m{s}\033[0m"
bold  = lambda s: f"\033[1m{s}\033[0m"

SCHEMA_HINT = (
    'Output a JSON object matching this schema:\n```\n{schema_hint}\n```'
)


def decode_escapes(text: str) -> str:
    """Decode unicode escapes like \\u202f and \\n in text."""
    if not isinstance(text, str):
        return str(text)
    try:
        # Handle unicode_escape for \uXXXX sequences
        if "\\u" in text:
            text = codecs.decode(text, "unicode_escape")
        # Handle common escapes
        return text.replace("\\n", "\n").replace("\\t", "\t")
    except Exception:
        return text


def get_llm(model_specs: dict = None):
    """Get LLM instance with optional overrides."""
    specs = {**DEFAULT_MODEL_SPECS, **(model_specs or {})}
    return ChatNVIDIA(**specs)


# =============================================================================
#                              Evaluation Schema
# =============================================================================

class EvaluationTrace(BaseModel):
    feedback: str = Field(description="Feedback noting strengths, weaknesses, and suggestions")
    score: int = Field(description="Score 0-10 (2=poor, 4=ok, 6=good, 8=great)")


EVAL_SYSTEM = """You assess reasoning traces of a research system.
Given: question → trace (reasoning steps) → answer.
Score on entailment, quality, thoroughness. Require 3+ distinct logical steps with new insights.
Penalize: placeholder content, redundant/identical entries, scaffold-like examples.
Final answer must be conversational with citations, not overly brief.
{SCHEMA_HINT}"""

evaluation_prompt = ChatPromptTemplate.from_messages([
    ("system", EVAL_SYSTEM.replace("{SCHEMA_HINT}", SCHEMA_HINT)),
    ("user", "TRACE: {trace}\n\nQUESTION: {question}\n\nANSWER: {answer}"),
])


def get_evaluation(case: dict, model_specs: dict = None) -> dict:
    """Evaluate a single case, returning {feedback, score}."""
    llm = get_llm(model_specs)
    schema = EvaluationTrace.model_json_schema()
    eval_chain = (
        evaluation_prompt.partial(schema_hint=json.dumps(schema, indent=2))
        | llm.with_structured_output(schema, strict=True).with_retry(
            wait_exponential_jitter=True, stop_after_attempt=3
        )
    )
    
    errors = []
    for attempt in range(3):
        try:
            result = eval_chain.invoke(case)
            # Normalize to dict
            if hasattr(result, "model_dump"):
                result = result.model_dump()
            elif hasattr(result, "dict"):
                result = result.dict()
            elif not isinstance(result, dict):
                result = {"feedback": str(result), "score": 0}
            
            if result.get("score") is not None and result.get("feedback"):
                return result
            errors.append(f"Invalid result: {result}")
        except Exception as e:
            errors.append(str(e))
    
    return {"feedback": f"Evaluation failed: {errors}", "score": 0}


# =============================================================================
#                              Test Registry (CRUD)
# =============================================================================

class TestRegistry:
    """Manages test results for selective re-running."""
    
    def __init__(self):
        self._results: Dict[int, Dict] = {}
        self._cases: Dict[int, Dict] = {}
    
    def add_result(self, idx: int, case: dict, evaluation: dict, score_delta: int = 0):
        self._cases[idx] = case
        self._results[idx] = {
            "evaluation": evaluation,
            "score_delta": score_delta,
            "timestamp": datetime.utcnow().isoformat(),
            "passed": evaluation.get("score", 0) >= 5,
        }
    
    def get(self, idx: int) -> Optional[Dict]:
        return self._results.get(idx)
    
    def list_all(self) -> Dict[int, Dict]:
        return dict(self._results)
    
    def list_failed(self) -> List[int]:
        return [i for i, r in self._results.items() if not r.get("passed")]
    
    def list_passed(self) -> List[int]:
        return [i for i, r in self._results.items() if r.get("passed")]
    
    def remove(self, idx: int):
        self._results.pop(idx, None)
        self._cases.pop(idx, None)
    
    def clear(self):
        self._results.clear()
        self._cases.clear()
    
    def rerun(self, idx: int, cases: List[Dict], model_specs: dict = None) -> Dict:
        if idx >= len(cases):
            return {"error": f"Index {idx} out of range"}
        
        case = cases[idx]
        self.remove(idx)
        
        try:
            evaluation = get_evaluation(case, model_specs)
            passed = evaluation.get("score", 0) >= 5
            self.add_result(idx, case, evaluation, 6 if passed else 0)
            return {"idx": idx, "evaluation": evaluation, "passed": passed}
        except Exception as e:
            self.add_result(idx, case, {}, 0)
            return {"idx": idx, "error": str(e), "passed": False}
    
    def rerun_failed(self, cases: List[Dict], model_specs: dict = None) -> List[Dict]:
        return [self.rerun(i, cases, model_specs) for i in self.list_failed()]


_registry = TestRegistry()
def get_registry() -> TestRegistry:
    return _registry


# =============================================================================
#                              Trace Visualization
# =============================================================================

def coerce_trace_step(step: Any) -> Tuple[str, str]:
    """Extract (role, text) from various trace step formats."""
    role, text = "", ""
    
    if isinstance(step, (list, tuple)) and len(step) >= 2:
        role, text = str(step[0] or ""), str(step[1] or "")
    elif isinstance(step, dict):
        role = str(step.get("role", ""))
        text = str(step.get("md") or step.get("markdown") or 
                   step.get("content") or step.get("text") or "")
    elif isinstance(step, str):
        text = step
    else:
        text = str(step)
    
    return role, decode_escapes(text)


def format_node_markdown(role: str, text: str, title: str) -> str:
    """Format node content as markdown."""
    text = decode_escapes(text.strip())
    role = role.strip()
    
    if role:
        role_label = "AI" if role.lower() in {"ai", "assistant"} else role.title()
        return f"## {title}\n\n**{role_label}:**\n\n{text}"
    return f"## {title}\n\n{text}"


def inject_hover_preview(html_path: str, injection_path: str = "/app/assessment/graph_injection.html") -> str:
    """Inject preview pane into PyVis HTML."""
    print(f"Injecting preview into: {html_path}")
    
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()
    
    with open(injection_path, "r", encoding="utf-8", errors="ignore") as f:
        injection = f.read()
    
    # Insert before </body> or append
    match = re.search(r"</body\s*>", html, re.IGNORECASE)
    if match:
        html = html[:match.start()] + "\n" + injection + "\n" + html[match.start():]
    else:
        html += "\n" + injection
    
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    return html_path


def visualize_traces(
    cases: list,
    output_file: str = "assessment_traces.html",
    model_specs: dict = None,
) -> str:
    """Generate PyVis HTML visualization of assessment traces."""
    try:
        import networkx as nx
        from pyvis.network import Network
    except ImportError:
        return "Error: pip install pyvis networkx"
    
    registry = get_registry()
    G = nx.DiGraph()
    
    # NVIDIA-themed colors
    colors = {
        "question": "#76B900",    # NVIDIA green
        "trace": "#24dbc9",       # Blue
        "answer_pass": "#76B900", # NVIDIA green
        "answer_fail": "#E53935", # Red
        "answer_none": "#757575", # Gray
        "evaluator": "#6e24db",   # Charcoal
        "summary": "#76B900",     # NVIDIA green
    }
    
    # Summary node
    summary = f"Total: {len(cases)} | Passed: {len(registry.list_passed())} | Failed: {len(registry.list_failed())}"
    G.add_node("summary", label="Summary", title=summary, md=f"## Summary\n\n{summary}",
               color=colors["summary"], size=30, shape="box")
    
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            continue
        
        result = registry.get(i)
        passed = result.get("passed") if result else None
        
        # Question node
        q_id = f"q_{i}"
        q_text = decode_escapes(str(case.get("question", "")))
        G.add_node(q_id, label=f"Q{i}", color=colors["question"], size=25,
                   md=format_node_markdown("user", q_text, f"Question {i}"),
                   title=f"Q{i}: {q_text[:100]}...")
        
        # Trace nodes
        trace = case.get("trace", [])
        if isinstance(trace, (str, dict)):
            trace = [trace]
        
        prev = q_id
        for j, step in enumerate(trace):
            t_id = f"t_{i}_{j}"
            role, text = coerce_trace_step(step)
            G.add_node(t_id, label=f"T{i}.{j}", color=colors["trace"], size=15,
                       md=format_node_markdown(role, text, f"Trace {i}.{j}"),
                       title=f"T{i}.{j}: {text[:80]}...")
            G.add_edge(prev, t_id)
            prev = t_id
        
        # Answer node
        a_id = f"a_{i}"
        a_text = decode_escapes(str(case.get("answer", "")))
        
        score_info = ""
        if result and result.get("evaluation"):
            ev = result["evaluation"]
            score_info = f"\n\n---\n**Score:** {ev.get('score', '?')}/10\n\n{ev.get('feedback', '')}"
        
        a_color = colors["answer_pass"] if passed else colors["answer_fail"] if passed is False else colors["answer_none"]
        G.add_node(a_id, label=f"A{i}", color=a_color, size=20,
                   md=format_node_markdown("assistant", a_text + score_info, f"Answer {i}"),
                   title=f"A{i}: {a_text[:80]}...")
        G.add_edge(prev, a_id)
        
        # Evaluator node
        e_id = f"e_{i}"
        ev = result.get("evaluation", {}) if result else {}
        model = (model_specs or DEFAULT_MODEL_SPECS).get("model", "unknown")
        eval_md = f"## Evaluation {i}\n\n**Model:** `{model}`\n**Score:** {ev.get('score', '?')}/10\n\n{ev.get('feedback', '')}"
        G.add_node(e_id, label=f"E{i}", color=colors["evaluator"], size=18,
                   md=eval_md, title=f"E{i}: Score {ev.get('score', '?')}")
        G.add_edge(a_id, e_id)
        G.add_edge(e_id, "summary")
    
    # Build PyVis network
    net = Network(height="700px", width="100%", directed=True, bgcolor="#121212")
    
    for node_id, data in G.nodes(data=True):
        net.add_node(node_id, **data)
    for u, v in G.edges():
        net.add_edge(u, v, color="#555555")
    
    net.set_options(json.dumps({
        "physics": {"hierarchicalRepulsion": {"springLength": 100, "nodeDistance": 120}, "solver": "hierarchicalRepulsion"},
        "layout": {"hierarchical": {"enabled": True, "direction": "LR", "sortMethod": "directed", "levelSeparation": 150}},
    }))
    
    net.save_graph(output_file)
    inject_hover_preview(output_file)
    return output_file


# =============================================================================
#                              Main Assessment Runner
# =============================================================================

def run_assessment(cases: list, model_specs: dict = None, visualization_file: str = "assessment_traces.html") -> Dict:
    """Run assessment on cases and return results."""
    print(bold("Evaluating agent...\n"))
    
    score, score_min, score_max = 0, 80, 100
    messages, exceptions = [], []
    registry = get_registry()
    registry.clear()
    
    required_keys = ("question", "trace", "answer")
    
    def check(cond, fail_msg, points=0):
        nonlocal score
        if cond:
            score += points
            return True
        messages.append(fail_msg)
        return False
    
    check(len(cases) >= 8, f"Need 8+ cases ({len(cases)} received)", 20)
    
    if len(cases) > 8:
        messages.append("Only considering first 8 cases.")
    cases = cases[:8]
    
    seen_q, seen_a = set(), set()
    
    for i, case in enumerate(cases):
        # Validation chain
        valid = (
            check(isinstance(case, dict), f"[Case {i}] Must be dict") and
            check(all(k in case for k in required_keys), f"[Case {i}] Missing keys: {required_keys}") and
            check(case.get("question") not in seen_q, f"[Case {i}] Duplicate question") and
            check(case.get("answer") not in seen_a, f"[Case {i}] Duplicate answer") and
            check(len(case.get("trace", [])) >= 2, f"[Case {i}] Need 3+ trace steps", 4)
        )
        
        if not valid:
            registry.add_result(i, case if isinstance(case, dict) else {}, {}, 0)
            continue
        
        seen_q.add(case.get("question"))
        seen_a.add(case.get("answer"))
        
        try:
            evaluation = get_evaluation(case, model_specs)
            messages.append(f"[Case {i}] Score: {evaluation.get('score')}/10 - {evaluation.get('feedback')}")
        except Exception as e:
            evaluation = {}
            exceptions.append(f"[Case {i}] {e}")
        
        passed = evaluation.get("score", 0) >= 5
        registry.add_result(i, case, evaluation, 6 if passed else 0)
        
        if not passed:
            messages.append(f"[Case {i}] Below threshold (need 5+)")
        else:
            score += 6
    
    print(f"\nScore required: {score_min}/{score_max}")
    
    result = {
        "score": score,
        "passed": score >= score_min,
        "messages": messages,
        "exceptions": exceptions,
        "model_specs": model_specs or DEFAULT_MODEL_SPECS,
        "registry_summary": {"total": len(registry.list_all()), "passed": len(registry.list_passed()), "failed": len(registry.list_failed())},
    }
    
    if score >= score_min:
        Path("/app/assessment/PASSED").touch()
        result["result"] = "Congratulations! You passed!"
    else:
        result["result"] = f"Score: {score}/{score_min} required. Keep trying!"
    
    if visualization_file:
        try:
            result["visualization"] = visualize_traces(cases, visualization_file, model_specs)
        except Exception as e:
            result["visualization_error"] = str(e)
    
    return result


# Convenience exports
def rerun_test(idx: int, cases: list, model_specs: dict = None) -> dict:
    return get_registry().rerun(idx, cases, model_specs)

def rerun_failed_tests(cases: list, model_specs: dict = None) -> list:
    return get_registry().rerun_failed(cases, model_specs)

def get_test_summary() -> dict:
    r = get_registry()
    return {"total": len(r.list_all()), "passed": r.list_passed(), "failed": r.list_failed()}

def show_traces(cases: list, output_file: str = "assessment_traces.html", model_specs: dict = None) -> str:
    return visualize_traces(cases, output_file, model_specs)