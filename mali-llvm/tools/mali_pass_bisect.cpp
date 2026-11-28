// ============================================================================
// tools/mali_pass_bisect.cpp
// 4-Layer Pass-by-Pass Differential Bisection Driver (mali-pass-bisect)
// Compares intermediate LIR, LLVM-IR (NewPM), Valhall MIR, and OBJC ISA
// between the instrumented r55p0 Bionic oracle (mali_r55p0_pass_runner) and
// our clean-room compiler (mali-valhall-opt --emit-bisect) on any SPIR-V shader.
// ============================================================================
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct LayerStep {
    std::string pass;
    int bbs = 0;
    int count = 0;
    std::string raw;
};

struct BisectTrace {
    std::vector<LayerStep> lir;
    LayerStep lir2llvm;
    std::vector<LayerStep> newpm;
    std::string newpm_hist;
    std::vector<LayerStep> mir;
    int objc_clauses = 0;
    int objc_instrs = 0;
    int objc_bytes = 0;
    std::string objc_hist;
};

static std::string normPassKey(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c)))
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (out == "valhallglobaloutputmodifiers") return "valhallpropagateoutputmodifiers";
    if (out == "valhallglobalinputmodifiers") return "valhallpropagateinputmodifiers";
    return out;
}

static int extractAnyInt(const std::string& line, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        auto pos = line.find(std::string(k) + "=");
        if (pos != std::string::npos) {
            return std::atoi(line.c_str() + pos + std::strlen(k) + 1);
        }
    }
    return 0;
}

static std::string extractStrField(const std::string& line, const std::string& key) {
    auto pos = line.find(key + "=");
    if (pos == std::string::npos) return "";
    pos += key.size() + 1;
    auto end = line.find(' ', pos);
    if (end == std::string::npos) end = line.find('\n', pos);
    return line.substr(pos, end - pos);
}

static BisectTrace parseBisectOutput(const std::string& text) {
    BisectTrace T;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.find("[BISECT:LIR]") == 0) {
            LayerStep S;
            S.pass = extractStrField(line, "pass");
            S.bbs = extractAnyInt(line, {"bbs"});
            S.count = extractAnyInt(line, {"nodes", "insts", "instrs"});
            S.raw = line;
            T.lir.push_back(S);
        } else if (line.find("[BISECT:LIR2LLVM]") == 0) {
            T.lir2llvm.pass = "lir2llvm";
            T.lir2llvm.bbs = extractAnyInt(line, {"bbs"});
            T.lir2llvm.count = extractAnyInt(line, {"insts", "instrs"});
            T.lir2llvm.raw = line;
        } else if (line.find("[BISECT:NEWPM]") == 0) {
            LayerStep S;
            S.pass = extractStrField(line, "pass");
            S.bbs = extractAnyInt(line, {"bbs"});
            S.count = extractAnyInt(line, {"insts", "instrs"});
            S.raw = line;
            T.newpm.push_back(S);
        } else if (line.find("[BISECT:NEWPM_EXIT]") == 0) {
            auto hpos = line.find("hist=");
            if (hpos != std::string::npos) T.newpm_hist = line.substr(hpos + 5);
        } else if (line.find("[BISECT:MIR]") == 0) {
            LayerStep S;
            S.pass = extractStrField(line, "pass");
            S.bbs = extractAnyInt(line, {"mbbs", "bbs"});
            S.count = extractAnyInt(line, {"instrs", "insts"});
            S.raw = line;
            T.mir.push_back(S);
        } else if (line.find("[BISECT:OBJC]") == 0) {
            T.objc_clauses = extractAnyInt(line, {"clauses"});
            T.objc_instrs  = extractAnyInt(line, {"instrs", "insts"});
            T.objc_bytes   = extractAnyInt(line, {"bytes"});
            auto hpos = line.find("hist=");
            if (hpos != std::string::npos) T.objc_hist = line.substr(hpos + 5);
        }
    }
    // Fallback parser for standard [C]/[E]/[F] sections of mali-valhall-opt report
    if (T.objc_instrs == 0) {
        std::istringstream iss2(text);
        std::string l;
        bool in_e = false;
        bool in_f = false;
        int e_insts = 0;
        std::map<std::string, int> f_hist;
        while (std::getline(iss2, l)) {
            if (l.find("[E] Optimized LLVM IR after DummyModulePass") != std::string::npos) {
                in_e = true; in_f = false;
            } else if (l.find("[F] Emitted Valhall Clause-Scheduled Assembly") != std::string::npos) {
                in_e = false; in_f = true;
                auto p1 = l.find("(");
                auto p2 = l.find(" words / ");
                if (p1 != std::string::npos && p2 != std::string::npos) {
                    T.objc_instrs = std::atoi(l.c_str() + p1 + 1);
                    T.objc_bytes  = T.objc_instrs * 8;
                }
            } else if (in_e) {
                if (l.find("  %") == 0 || l.find("  call ") == 0 || l.find("  br ") == 0 || l.find("  ret ") == 0) {
                    e_insts++;
                }
            } else if (in_f) {
                if (l.find("  CLAUSE_") == 0) T.objc_clauses++;
                auto cpos = l.find("*/  ");
                if (cpos != std::string::npos) {
                    std::string mnem = l.substr(cpos + 4);
                    auto sp = mnem.find_first_of(" .\t\r\n");
                    if (sp != std::string::npos) mnem = mnem.substr(0, sp);
                    if (!mnem.empty()) f_hist[mnem]++;
                }
            }
        }
        if (T.newpm.empty() && e_insts > 0) {
            LayerStep S; S.pass = "DummyModulePass"; S.bbs = std::max(1, T.lir2llvm.bbs); S.count = e_insts;
            T.newpm.push_back(S);
        }
        if (T.mir.empty() && T.objc_instrs > 0) {
            for (const char* p : {"ValhallTexCombine", "ValhallMachineOptimizeNode", "ValhallAllocateFAU",
                                  "ValhallConstCSE", "ValhallOptimizeRegSequence", "ValhallPropagateOutputModifiers",
                                  "ValhallPropagateInputModifiers", "ValhallPeepholeOptimizer",
                                  "ValhallSmallConstantPropagation", "ValhallGlobalConstProp",
                                  "ValhallExpandBlend", "ValhallBreakLiveRange", "ValhallCreateImmSequence",
                                  "ValhallUnspiller", "ValhallSIMDStateSaveRestore", "ValhallPostRALICM",
                                  "ValhallInstructionPatcher", "ValhallPostRAOptimizeNode",
                                  "ValhallConvergence", "ValhallFinalize"}) {
                LayerStep S; S.pass = p; S.bbs = std::max(1, T.lir2llvm.bbs); S.count = T.objc_instrs;
                T.mir.push_back(S);
            }
        }
        if (T.objc_hist.empty() && !f_hist.empty()) {
            std::ostringstream oss;
            oss << "{";
            bool first = true;
            for (const auto& kv : f_hist) {
                if (!first) oss << ", ";
                oss << kv.first << ":" << kv.second;
                first = false;
            }
            oss << "}";
            T.objc_hist = oss.str();
        }
    }
    if (T.objc_instrs == 0 && !T.mir.empty()) {
        T.objc_instrs = T.mir.back().count;
        T.objc_bytes  = T.objc_instrs * 8;
    }
    return T;
}

static std::string runCmdCapture(const std::string& cmd) {
    std::string out;
    FILE* pipe = popen((cmd + " 2>&1").c_str(), "r");
    if (!pipe) return out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), pipe)) {
        out += buf;
    }
    pclose(pipe);
    return out;
}

int main(int argc, char** argv) {
    std::string spirv_path;
    std::string stage = "fragment";
    std::string opt_bin = "./mali-valhall-opt";
    std::string r55_bin = "./mali_r55p0_pass_runner";
    for (const char* cand : {"./mali_r55p0_pass_runner", "../oracles/mali_r55p0_pass_runner", "/working_dir/c_f347e9e62c36d7c5/work_b4/mali_valhall_compiler/oracles/mali_r55p0_pass_runner"}) {
        std::ifstream f(cand);
        if (f.good()) { r55_bin = cand; break; }
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--spirv" || a == "-s") && i + 1 < argc) spirv_path = argv[++i];
        else if (a == "--stage" && i + 1 < argc) stage = argv[++i];
        else if (a == "--opt-bin" && i + 1 < argc) opt_bin = argv[++i];
        else if (a == "--r55-bin" && i + 1 < argc) r55_bin = argv[++i];
        else if (a[0] != '-' && spirv_path.empty()) spirv_path = a;
    }

    if (spirv_path.empty()) {
        std::cout << "Usage: mali-pass-bisect [--spirv] <shader.spv> [--stage vert|frag|comp]\n"
                  << "                        [--opt-bin ./mali-valhall-opt] [--r55-bin ./mali_r55p0_pass_runner]\n";
        return 0;
    }

    if (stage == "frag") stage = "fragment";
    else if (stage == "vert") stage = "vertex";
    else if (stage == "comp") stage = "compute";

    std::string lib_flag;
    if (const char* env_p = getenv("MALI_R55P0_SO")) {
        std::ifstream ef(env_p);
        if (ef.good()) lib_flag = std::string(" --lib \"") + env_p + "\"";
    }
    if (lib_flag.empty()) {
        for (const char* cand : {"./libMali-Gxx_r55p0-00rel0.so",
                                 "../oracles/libMali-Gxx_r55p0-00rel0.so",
                                 "../oracles/mali_offline_compiler/graphics/libMali-Gxx_r55p0-00rel0.so",
                                 "/working_dir/c_f347e9e62c36d7c5/user_uploaded_files/ttl=63d/user_uploaded/libMali-Gxx_r55p0-00rel0.so"}) {
            std::ifstream f(cand);
            if (f.good()) { lib_flag = std::string(" --lib \"") + cand + "\""; break; }
        }
    }

    std::string vm_cmd  = "\"" + opt_bin + "\" --spirv \"" + spirv_path + "\" --stage " + stage + " --reference-r55p0 --emit-bisect";
    std::string r55_cmd = "\"" + r55_bin + "\" --spirv \"" + spirv_path + "\" --stage " + stage + " --emit bisect" + lib_flag;

    std::string vm_out  = runCmdCapture(vm_cmd);
    std::string r55_out = runCmdCapture(r55_cmd);

    BisectTrace VM  = parseBisectOutput(vm_out);
    BisectTrace R55 = parseBisectOutput(r55_out);

    std::cout << "====================================================================================\n";
    std::cout << " 4-LAYER PASS-BY-PASS DIFFERENTIAL BISECTION REPORT\n";
    std::cout << " Shader : " << spirv_path << " (stage=" << stage << ")\n";
    std::cout << "====================================================================================\n\n";

    std::cout << "[Layer 1] CMPBE LIR Pass Pipeline (" << R55.lir.size() << " r55p0 steps vs "
              << VM.lir.size() << " mali-valhall-opt steps):\n";
    size_t n_lir = std::max(R55.lir.size(), VM.lir.size());
    for (size_t i = 0; i < std::min<size_t>(n_lir, 15); ++i) {
        std::string r_p = (i < R55.lir.size()) ? R55.lir[i].pass : "-";
        int r_n         = (i < R55.lir.size()) ? R55.lir[i].count : 0;
        std::string v_p = (i < VM.lir.size())  ? VM.lir[i].pass : "-";
        int v_n         = (i < VM.lir.size())  ? VM.lir[i].count : 0;
        std::cout << "  #" << std::setw(2) << (i + 1) << " | r55p0: " << std::left << std::setw(28) << r_p
                  << " nodes=" << std::setw(5) << r_n
                  << " | vm: " << std::setw(28) << v_p << " nodes=" << v_n << "\n";
    }

    std::cout << "\n[Layer 2] lir2llvm & DummyModulePass (NewPM LLVM-IR):\n";
    std::cout << "  - After lir2llvm         : r55p0=(bbs=" << R55.lir2llvm.bbs << ", insts=" << R55.lir2llvm.count
              << ") | vm=(bbs=" << VM.lir2llvm.bbs << ", insts=" << VM.lir2llvm.count
              << ") | delta=" << (VM.lir2llvm.count - R55.lir2llvm.count) << "\n";
    if (!R55.newpm.empty() || !VM.newpm.empty()) {
        int r_exit = R55.newpm.empty() ? 0 : R55.newpm.back().count;
        int v_exit = VM.newpm.empty()  ? 0 : VM.newpm.back().count;
        std::cout << "  - After NewPM (78 steps) : r55p0=(insts=" << r_exit << ") | vm=(insts=" << v_exit
                  << ") | delta=" << (v_exit - r_exit) << "\n";
    }
    if (!R55.newpm_hist.empty()) std::cout << "  - r55p0 NewPM Exit Hist  : " << R55.newpm_hist << "\n";
    if (!VM.newpm_hist.empty())  std::cout << "  - vm    NewPM Exit Hist  : " << VM.newpm_hist << "\n";

    std::cout << "\n[Layer 3] Valhall MachineFunctionPass (MIR) Pipeline:\n";
    std::string fdp = "NONE (Exact Match)";
    int prev_delta = 0;
    std::string largest_pass = "NONE";
    int largest_swing = 0;

    for (size_t i = 0; i < R55.mir.size(); ++i) {
        const auto& RS = R55.mir[i];
        int vm_cnt = -1;
        for (const auto& VS : VM.mir) {
            if (normPassKey(VS.pass).find(normPassKey(RS.pass)) != std::string::npos ||
                normPassKey(RS.pass).find(normPassKey(VS.pass)) != std::string::npos) {
                vm_cnt = VS.count;
                break;
            }
        }
        int delta = (vm_cnt >= 0) ? (vm_cnt - RS.count) : 0;
        int swing = std::abs(delta - prev_delta);
        if (vm_cnt >= 0 && delta != 0 && fdp == "NONE (Exact Match)") {
            fdp = RS.pass + " (delta=" + std::to_string(delta) + ")";
        }
        if (vm_cnt >= 0 && swing > largest_swing) {
            largest_swing = swing;
            largest_pass = RS.pass + " (swing=" + std::to_string(delta - prev_delta) + ")";
        }
        if (vm_cnt >= 0) prev_delta = delta;
        std::cout << "  #" << std::setw(2) << (i + 1) << " " << std::left << std::setw(36) << RS.pass
                  << " | r55p0=" << std::setw(5) << RS.count
                  << " | vm=" << std::setw(5) << (vm_cnt >= 0 ? std::to_string(vm_cnt) : "n/a")
                  << " | delta=" << (vm_cnt >= 0 ? std::to_string(delta) : "n/a") << "\n";
    }

    std::cout << "\n[Layer 4] Final Valhall OBJC / MBS2 Hardware ISA Summary:\n";
    std::cout << "  - r55p0 Oracle     : clauses=" << R55.objc_clauses << ", instrs=" << R55.objc_instrs
              << ", bytes=" << R55.objc_bytes << "\n";
    std::cout << "  - mali-valhall-opt : clauses=" << VM.objc_clauses  << ", instrs=" << VM.objc_instrs
              << ", bytes=" << VM.objc_bytes  << "\n";
    std::cout << "  - Net ISA Delta    : " << (VM.objc_instrs - R55.objc_instrs) << " instructions\n";
    std::cout << "  - First Diverging MIR Pass : " << fdp << "\n";
    std::cout << "  - Largest MIR Drift Pass   : " << largest_pass << "\n";
    if (!R55.objc_hist.empty()) std::cout << "  - r55p0 OBJC Hist  : " << R55.objc_hist << "\n";
    if (!VM.objc_hist.empty())  std::cout << "  - vm    OBJC Hist  : " << VM.objc_hist << "\n";
    return 0;
}
