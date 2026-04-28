import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import CLASSES


PATTERNS: dict[str, list[str]] = {
    "Security Alert": [
        r"login.{0,20}fail",
        r"fail.{0,20}login",
        r"fail.{0,20}auth",
        r"auth.{0,20}fail",
        r"unauthorized.{0,20}access",
        r"access.{0,20}attempt",
        r"security.{0,15}(breach|alert|threat)",
        r"(breach|intrusion).{0,20}detect",
        r"multiple.{0,20}(fail|attempt)",
        r"potential.{0,20}breach",
        r"abnormal.{0,20}(behavior|activity|pattern)",
        r"brute.{0,10}force",
        r"privilege.{0,15}escalat",
        r"suspicious.{0,20}(login|activity|access)",
        r"account.{0,20}lock",
        r"malicious.{0,20}(payload|request|activity)",
        r"session.{0,15}hijack",
        r"(injection|xss|sql.{0,5}inject)",
        r"port.{0,10}scan",
        r"ddos.{0,15}(attack|pattern|detect)",
        r"blacklist.{0,10}ip",
        r"firewall.{0,15}block",
        r"root.{0,15}login.{0,15}(attempt|external|unauthorized)",
        r"ssl.{0,15}(mismatch|invalid|error)",
        r"two.factor.{0,20}bypass",
    ],
    "Resource Usage": [
        r"(used_ram|used_cpu|phys_disk|phys_ram|mem_used|mem_total)\s*[=:]",
        r"\d+\s*(MB|GB|TB).{0,30}(used|total|free|limit|allocated)",
        r"(used|total|free).{0,30}\d+\s*(MB|GB|TB)",
        r"(cpu|memory|mem|disk|heap|swap|cache|buffer).{0,20}\d+\s*%",
        r"\d+\s*%.{0,20}(cpu|memory|mem|disk|capacity|utilization)",
        r"total\s+(memory|ram|disk).{0,20}\d+",
        r"(memory|cpu|disk|network|bandwidth).{0,15}(pressure|exhaust|throttl|limit|breach|high)",
        r"(load|iops|latency|throughput).{0,20}(average|exceeded|threshold|queue)",
        r"(thread|connection)\s*pool.{0,20}(exhaust|at\s*\d+%|full)",
        r"(gc|garbage.collect).{0,15}pause",
        r"container.{0,20}(memory|cpu).{0,20}(limit|reached)",
        r"(heap|jvm).{0,20}(memory|usage|used)",
        r"packet.{0,10}loss",
        r"queue.{0,10}depth",
        r"filesystem.{0,20}(capacity|usage|\d+%)",
        r"\[instance.{0,5}:.{0,20}\]",
        r"\[node.{0,5}:.{0,20}\]",
    ],
    "Workflow Error": [
        r"escalation.{0,20}(fail|undefined|error|rule)",
        r"undefined.{0,20}(level|escalation|priority|config)",
        r"could\s+not\s+complete",
        r"task.{0,20}(fail|could not|assignment.{0,10}fail)",
        r"rule.{0,20}execution.{0,20}fail",
        r"workflow.{0,20}(fail|abort|terminat|stall)",
        r"pipeline.{0,20}(fail|abort|error|terminat)",
        r"job.{0,20}(fail|abort|crash|exit code)",
        r"retry.{0,15}(limit|exceeded|exhaust)",
        r"dependency.{0,20}(fail|resolution|missing)",
        r"deployment.{0,20}roll.?back",
        r"(order|request).{0,20}(fail|could not|processing\s+fail)",
        r"notification.{0,20}(fail|delivery.{0,10}fail)",
        r"(report|batch).{0,20}(fail|generation.{0,10}fail)",
        r"(lock|conflict).{0,20}(fail|table|resource)",
        r"integration.{0,20}(fail|error|return.{0,10}error)",
        r"sla.{0,15}breach",
        r"config.{0,15}(fail|invalid|missing|validation)",
        r"schema.{0,10}mismatch",
        r"health.{0,10}check.{0,10}fail",
        r"cron.{0,20}(miss|skip|fail)",
        r"approval.{0,15}(stall|fail|pending)",
        r"message.{0,10}queue.{0,20}(crash|fail|consumer)",
        r"transaction.{0,20}(rollback|fail|constraint)",
        r"(service|api).{0,20}(timeout|timed\s*out)",
        r"invalid.{0,20}(priority|recipient|field|config)",
    ],
}

_compiled: dict[str, list[re.Pattern]] = {
    label: [re.compile(p, re.IGNORECASE) for p in patterns]
    for label, patterns in PATTERNS.items()
}


class RegexClassifier:
    def classify(self, text: str) -> str | None:
        """Return the matched class label or None if no pattern matches."""
        for label in CLASSES:
            for pattern in _compiled[label]:
                if pattern.search(text):
                    return label
        return None


if __name__ == "__main__":
    clf = RegexClassifier()
    samples = [
        "Multiple login failures occurred on user 9052 account",
        "[instance: bf8a4] Total memory: 64172 MB, used: 512.00 MB",
        "Escalation rule execution failed for ticket ID 9807 - undefined escalation level",
        "Something completely different that won't match",
    ]
    for s in samples:
        print(f"{clf.classify(s)!r:20s} | {s}")
