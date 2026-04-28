"""Generate synthetic labeled log dataset for training and testing."""
import random
import csv
import os

random.seed(42)

SECURITY_TEMPLATES = [
    "Multiple login failures occurred on user {uid} account",
    "Abnormal system behavior on server {sid}, potential security breach",
    "Unauthorized access attempt detected for user {uid}",
    "Failed authentication for user {uid} from IP {ip}",
    "Security alert: brute force attack detected on server {sid}",
    "Suspicious login activity for account {uid} from unknown location",
    "Firewall blocked unauthorized connection from {ip} to port {port}",
    "User {uid} account locked after {n} failed login attempts",
    "Potential security breach detected on host {host}",
    "Intrusion detection system triggered on server {sid}",
    "Privilege escalation attempt by user {uid}",
    "Malicious payload detected in request from {ip}",
    "Session hijacking attempt identified for user {uid}",
    "Anomalous access pattern detected: user {uid} accessing restricted resource",
    "Critical: root login attempted from external IP {ip}",
    "SSL certificate mismatch detected on {host}",
    "API key {uid} used from blacklisted IP {ip}",
    "Cross-site scripting attempt blocked from {ip}",
    "SQL injection attempt detected from {ip}",
    "Unauthorized file access attempt by user {uid} on {host}",
    "Account {uid} flagged for suspicious activity",
    "Repeated password reset attempts for user {uid}",
    "Two-factor authentication bypass attempt for user {uid}",
    "Port scan detected from IP {ip} on server {sid}",
    "DDoS attack pattern detected originating from {ip}",
]

RESOURCE_TEMPLATES = [
    "[instance: {inst}] Total memory: {total}MB, used: {used}MB",
    "phys_ram={total}MB used_ram={used}MB phys_disk={disk}GB",
    "CPU utilization at {cpu}% on server {sid}",
    "Disk usage at {pct}% on volume {vol} of host {host}",
    "Memory pressure detected: {used}MB of {total}MB in use",
    "Network bandwidth at {bw}MB/s, approaching limit on {host}",
    "[node:{inst}] cpu={cpu}% mem_used={used}MB mem_total={total}MB disk={disk}GB",
    "High memory usage: process {proc} consuming {used}MB",
    "Swap space usage at {pct}% on server {sid}",
    "Load average exceeded threshold: {load} on {host}",
    "GPU memory: {used}MB used of {total}MB total on {inst}",
    "Database connection pool at {pct}% capacity on {host}",
    "Thread pool exhausted: {n} threads active on {inst}",
    "I/O wait time {ms}ms, disk {vol} queue depth {n}",
    "Cache hit ratio dropped to {pct}% on {host}",
    "Heap memory: {used}MB used, {total}MB allocated for {proc}",
    "Container {inst} memory limit reached: {used}MB / {total}MB",
    "CPU throttling detected on {inst}: {cpu}% usage",
    "Storage IOPS at {n} on volume {vol}, threshold is {thresh}",
    "JVM GC pause: {ms}ms, heap {used}MB / {total}MB",
    "Filesystem {vol} at {pct}% capacity, {used}GB of {total}GB used",
    "Packet loss at {pct}% on network interface {inst}",
    "Queue depth {n} on {host}, processing latency {ms}ms",
    "Buffer pool: {used}MB used of {total}MB on {host}",
    "Pod {inst} CPU request exceeded: {cpu}% of allocated limit",
]

WORKFLOW_TEMPLATES = [
    "Escalation rule execution failed for ticket ID {tid} - undefined escalation level",
    "Task assignment for TeamID {team} could not complete due to invalid priority level",
    "Workflow {wf} step {step} failed: {reason}",
    "Pipeline {pipe} aborted at stage {stage} due to timeout",
    "Job {job} failed with exit code {code} in queue {queue}",
    "Scheduled task {task} did not complete within the expected window",
    "Order processing failed for order ID {oid}: {reason}",
    "Retry limit exceeded for job {job} after {n} attempts",
    "Dependency resolution failed for module {mod}: missing {dep}",
    "Deployment {dep} rolled back due to health check failure on {host}",
    "Data pipeline {pipe} failed at transformation step: {reason}",
    "API call to {svc} timed out after {ms}ms in workflow {wf}",
    "Notification delivery failed for event {eid}: invalid recipient",
    "Report generation for {report} failed: insufficient data",
    "Batch job {job} skipped due to lock conflict on table {tbl}",
    "Integration with {svc} returned error {code}: {reason}",
    "User workflow {wf} terminated: missing required field {field}",
    "Message queue {queue} consumer {job} crashed unexpectedly",
    "SLA breach: ticket {tid} response time exceeded {n} minutes",
    "Config validation failed for service {svc}: {reason}",
    "Event {eid} dropped due to schema mismatch in pipeline {pipe}",
    "Rollback triggered for transaction {tid} due to constraint violation",
    "Service {svc} health check failed {n} consecutive times",
    "Cron job {job} missed scheduled run at {time}",
    "Approval workflow {wf} stalled: approver {uid} not reachable",
]


def _fill(template):
    return template.format(
        uid=f"user_{random.randint(1000, 9999)}",
        sid=f"server-{random.randint(10, 99)}",
        ip=f"{random.randint(1,254)}.{random.randint(0,254)}.{random.randint(0,254)}.{random.randint(1,254)}",
        port=random.choice([22, 80, 443, 3306, 5432, 8080]),
        host=f"host-{random.randint(1, 50)}.internal",
        n=random.randint(3, 20),
        inst=f"bf{random.randint(1000,9999)}",
        total=random.choice([8192, 16384, 32768, 65536]),
        used=random.randint(512, 4096),
        disk=random.randint(50, 500),
        cpu=round(random.uniform(70, 99), 1),
        pct=round(random.uniform(60, 99), 1),
        vol=f"/dev/sd{random.choice('abcde')}",
        bw=random.randint(100, 1000),
        proc=f"proc_{random.randint(1000, 9999)}",
        load=round(random.uniform(5.0, 30.0), 2),
        ms=random.randint(100, 5000),
        thresh=random.randint(1000, 5000),
        tid=f"TKT-{random.randint(1000, 9999)}",
        team=f"TEAM-{random.randint(100, 999)}",
        wf=f"WF-{random.randint(100, 999)}",
        step=random.randint(1, 10),
        reason=random.choice(["null pointer exception", "timeout", "invalid config", "missing dependency", "quota exceeded"]),
        pipe=f"pipeline-{random.randint(1, 20)}",
        stage=random.choice(["extract", "transform", "load", "validate", "publish"]),
        job=f"job-{random.randint(100, 999)}",
        code=random.choice([1, 2, 127, 137, 143]),
        queue=f"queue-{random.randint(1, 10)}",
        task=f"task-{random.randint(100, 999)}",
        oid=f"ORD-{random.randint(10000, 99999)}",
        mod=f"module-{random.randint(1, 20)}",
        dep=f"dep-{random.randint(1, 10)}",
        svc=random.choice(["auth-service", "payment-api", "user-db", "notification-svc", "analytics"]),
        report=f"report-{random.randint(1, 50)}",
        tbl=f"table_{random.choice(['orders', 'users', 'events', 'logs'])}",
        field=random.choice(["email", "priority", "assignee", "due_date", "category"]),
        eid=f"EVT-{random.randint(1000, 9999)}",
        time=f"{random.randint(0,23):02d}:{random.randint(0,59):02d}",
    )


def generate(n_per_class=400):
    rows = []
    for label, templates in [
        ("Security Alert", SECURITY_TEMPLATES),
        ("Resource Usage", RESOURCE_TEMPLATES),
        ("Workflow Error", WORKFLOW_TEMPLATES),
    ]:
        for _ in range(n_per_class):
            tmpl = random.choice(templates)
            rows.append({"text": _fill(tmpl), "label": label})
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from sklearn.model_selection import train_test_split

    rows = generate(n_per_class=400)
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    out_dir = os.path.join(os.path.dirname(__file__), "processed")
    os.makedirs(out_dir, exist_ok=True)

    for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        path = os.path.join(out_dir, f"{split}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "label"])
            writer.writeheader()
            writer.writerows([{"text": t, "label": l} for t, l in zip(X, y)])
        print(f"Saved {len(X)} rows to {path}")
