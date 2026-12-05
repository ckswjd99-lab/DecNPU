#pragma once
// memdec: scheduler plan file (memsched -> JSON "mdplan" v1) loader of the host runtime.
//
// GGML_HEXAGON_MDPLAN=<path> (or MDPLAN=<path>): the plan is parsed, validated against the runtime's feasibility rules
// (the flag dependencies found by the S3-lite closed loop, the VTCM partition, the model it was made for) and resolved into
// the runtime's configuration keys, which ggml_hexagon_init then turns into the DSP-side configuration words
// (md_flags/md_flags2/md_flags3, ring size, QCAP, fusion mask, ...) exactly as for a hand-written env-flag set.
// A key that is already set in the environment wins over the plan (experiment override) and is logged.
// An infeasible plan aborts with the list of violated rules; MDPLAN_LINT=1 additionally lints the effective config.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct md_plan_result {
    std::vector<std::pair<std::string, std::string>> keys;   // resolved config keys in a fixed order
    std::vector<std::string> errors;                         // violated feasibility rules (plan not executable as written)
    std::vector<std::string> warnings;
    std::string name;
    uint32_t    id = 0;                                      // FNV-1a of the file bytes
    // model fingerprint (checked against the loaded weights by md_plan_check_tensor)
    int64_t n_layer = 0, d_model = 0, d_ff = 0, n_q = 0, n_kv_dim = 0, vocab = 0;
};

// parse + validate + lower one plan file (no side effects); returns false if the file cannot be read/parsed
void md_plan_reserve_check(const std::vector<std::pair<std::string, std::string>> & keys, int64_t vtcm, std::vector<std::string> & errs);
bool md_plan_resolve(const char * path, md_plan_result & r);

// lint a key set (silent-drop flag dependencies of the memdec runtime); appends to warnings
void md_plan_lint(const std::vector<std::pair<std::string, std::string>> & keys, std::vector<std::string> & warnings);

// ggml_hexagon_init: load the plan named by GGML_HEXAGON_MDPLAN / MDPLAN (if any) and apply it (setenv without overwrite)
int  md_plan_init(void);

// set_tensor: once a plan is active, check the weight shapes against the plan's model block (aborts on mismatch)
void md_plan_check_tensor(const char * name, int64_t ne0, int64_t ne1);
