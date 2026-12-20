"""41 dac trung SOC-MLD, chia theo tang.

Ten cot khop dung header cua dataset.csv do extractor 41 dac trung sinh ra.
"""

L3L4_FLOW = [
    "f_flow_duration", "f_flow_pkts_total", "f_flow_bytes_total",
    "f_tcp_syn", "f_tcp_ack", "f_tcp_fin", "f_tcp_rst",
]

L7_PAYLOAD = [
    "f_has_sqli", "f_has_xss", "f_has_lfi", "f_has_cmd", "f_has_ssrf",
    "f_has_traversal", "f_is_scanner_ua", "f_query_len", "f_path_depth",
    "f_has_encoded", "f_has_sql_comment",
]

L7_TIME = [
    "f_req_count_1s", "f_req_rate_1s", "f_req_count_10s", "f_req_rate_10s",
    "f_req_count_60s", "f_req_rate_60s", "f_error_ratio_10s",
    "f_unique_paths_10s", "f_404_count_10s", "f_404_count_60s",
]

NIDS = [
    "f_suricata_alerts_60s", "f_suricata_high_sev_60s", "f_suricata_unique_sigs",
    "f_flow_pkts_out_60s", "f_flow_pkts_in_60s", "f_flow_bytes_out_60s",
    "f_flow_syn_ratio", "f_flow_count_60s",
]

SESSION = [
    "f_session_req_count", "f_session_duration", "f_session_unique_paths",
    "f_session_error_count", "f_session_req_rate",
]

LAYER_GROUPS = {
    "L3L4_flow": L3L4_FLOW,
    "L7_payload": L7_PAYLOAD,
    "L7_time": L7_TIME,
    "NIDS": NIDS,
    "session": SESSION,
}

FEATURES = L3L4_FLOW + L7_PAYLOAD + L7_TIME + NIDS + SESSION
assert len(FEATURES) == 41, len(FEATURES)

# Hanh dong da tang
ALLOW, RATELIMIT, REDIRECT, BLOCK = 0, 1, 2, 3
ACTION_NAMES = {ALLOW: "Allow", RATELIMIT: "RateLimit", REDIRECT: "Redirect", BLOCK: "Block"}
ACTION_LAYER = {ALLOW: "-", RATELIMIT: "L7", REDIRECT: "L7", BLOCK: "L3/L4"}
N_STATUS = 4  # one-hot trang thai phong thu hien tai
