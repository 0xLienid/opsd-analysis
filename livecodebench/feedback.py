import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from livecodebench.code_execution import (
    extract_python_code,
    run_test_cases,
    TestCaseResult,
)


@dataclass
class FeedbackResult:
    feedback_text: str
    success: bool
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class DetailedFeedback:
    environment_feedback: str
    test_results: List[TestCaseResult]
    all_passed: bool
    outside_feedback: Optional[str] = None


def compute_reward(feedback_result: FeedbackResult) -> float:
    metadata = feedback_result.metadata or {}
    total = metadata.get("total_count", 0)
    if total == 0:
        return 0.0
    return metadata.get("passed_count", 0) / total


def format_test_results(test_results: List[TestCaseResult], max_results: int = 5) -> str:
    if not test_results:
        return "No test cases were executed."

    lines = []
    passed_count = sum(1 for r in test_results if r.passed)
    total_count = len(test_results)

    lines.append(f"Test Results: {passed_count}/{total_count} passed")
    lines.append("")

    for i, result in enumerate(test_results[:max_results]):
        lines.append(f"Test Case {i + 1}:")
        lines.append(
            f"  Input: {result.input[:100]}{'...' if len(result.input) > 100 else ''}")
        lines.append(
            f"  Expected: {result.expected_output[:100]}{'...' if len(result.expected_output) > 100 else ''}")
        lines.append(
            f"  Actual: {result.actual_output[:100]}{'...' if len(result.actual_output) > 100 else ''}")

        if result.passed:
            lines.append("  Status: PASSED")
        else:
            lines.append("  Status: FAILED")
            if result.timed_out:
                lines.append("  Error: Execution timed out")
            elif result.error_message:
                error = result.error_message[:500]
                if len(result.error_message) > 500:
                    error += "..."
                lines.append(f"  Error: {error}")

        lines.append("")

    if len(test_results) > max_results:
        remaining = len(test_results) - max_results
        lines.append(f"... and {remaining} more test cases")

    return "\n".join(lines)


def get_environment_feedback(
    prompt: str,
    completion: str,
    example: Dict[str, Any],
    timeout_seconds: int = 10,
) -> FeedbackResult:
    code = extract_python_code(completion)

    public_tests_raw = example.get("public_test_cases", "[]")
    try:
        if isinstance(public_tests_raw, str):
            public_tests = json.loads(public_tests_raw)
        else:
            public_tests = public_tests_raw
    except json.JSONDecodeError:
        public_tests = []

    if not public_tests:
        return FeedbackResult(
            feedback_text="No public test cases available for this problem.",
            success=False,
            metadata={"test_results": [], "all_passed": False},
        )

    all_passed, test_results = run_test_cases(
        code=code,
        test_cases=public_tests,
        timeout_seconds=timeout_seconds,
        stop_on_first_failure=False,
    )

    feedback_text = format_test_results(test_results)

    return FeedbackResult(
        feedback_text=feedback_text,
        success=all_passed,
        metadata={
            "test_results": [
                {
                    "input": r.input,
                    "expected": r.expected_output,
                    "actual": r.actual_output,
                    "passed": r.passed,
                    "error": r.error_message,
                }
                for r in test_results
            ],
            "all_passed": all_passed,
            "passed_count": sum(1 for r in test_results if r.passed),
            "total_count": len(test_results),
        },
    )
