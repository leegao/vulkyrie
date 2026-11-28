#pragma once
// ============================================================================
// mali_valhall_llvm_passes.cpp
// Amalgamated Single-File C++17 End-to-End SPIR-V -> CMPBE LIR -> LTO ->
// lir2llvm -> MaliScalarizer & DummyModulePass (NewPM) -> Valhall Backend
// Reverse-Engineered from ARM Mali Valhall Driver libGLES_mali.so (r54p3-00eac0)
// Build: g++ -std=c++17 -O2 -Wall -Wextra mali_valhall_llvm_passes.cpp -o mali-valhall-opt
// ============================================================================

// ----------------------------------------------------------------------------
// FILE: include/llvm_compat/LLVMCompat.h
// ----------------------------------------------------------------------------
// ============================================================================
// LLVMCompat.h — Full-Featured LLVM 15 C++ IR, MIR, PassManager & Type System
// ============================================================================
// Supports both system LLVM (-DUSE_SYSTEM_LLVM=1) and standalone C++17 builds
// with complete Type, Constant, Instruction, BasicBlock, Function, Module,
// Use/Def chains, RAUW (replaceAllUsesWith), Instruction erasing/cloning,
// MachineInstr, Valhall Clause/Modifier encoding, and NewPM/LegacyPM engines.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>
#include <array>
#include <map>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <memory>
#include <functional>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <cassert>

#if defined(USE_SYSTEM_LLVM) && __has_include(<llvm/IR/Module.h>)
#include <llvm/Pass.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/MachineInstr.h>
#include <llvm/CodeGen/MachineFunctionPass.h>
#include <llvm/CodeGen/TargetPassConfig.h>
#include <llvm/Target/TargetMachine.h>
#else

namespace llvm {

using AnalysisKey = const void*;
using PassID = const void*;

class StringRef {
    const char* Data = "";
    size_t Length = 0;
public:
    constexpr StringRef() = default;
    constexpr StringRef(const char* Str) : Data(Str ? Str : ""), Length(Str ? std::char_traits<char>::length(Str) : 0) {}
    StringRef(const std::string& S) : Data(S.data()), Length(S.size()) {}
    constexpr StringRef(const char* D, size_t L) : Data(D), Length(L) {}
    const char* data() const { return Data; }
    size_t size() const { return Length; }
    bool empty() const { return Length == 0; }
    std::string str() const { return std::string(Data, Length); }
    bool startswith(StringRef Prefix) const {
        return Length >= Prefix.Length && std::memcmp(Data, Prefix.Data, Prefix.Length) == 0;
    }
    bool contains(StringRef Sub) const {
        return std::string_view(Data, Length).find(std::string_view(Sub.Data, Sub.Length)) != std::string_view::npos;
    }
    std::pair<StringRef, StringRef> split(char Separator) const {
        for (size_t i = 0; i < Length; ++i) {
            if (Data[i] == Separator) {
                return {StringRef(Data, i), StringRef(Data + i + 1, Length - i - 1)};
            }
        }
        return {*this, StringRef()};
    }
    bool operator==(StringRef RHS) const { return Length == RHS.Length && std::memcmp(Data, RHS.Data, Length) == 0; }
    bool operator!=(StringRef RHS) const { return !(*this == RHS); }
    bool operator<(StringRef RHS) const { return std::string_view(Data, Length) < std::string_view(RHS.Data, RHS.Length); }
};

template <typename T, unsigned N = 4>
using SmallVector = std::vector<T>;

template <typename T>
using SmallVectorImpl = std::vector<T>;

template <typename T>
using ArrayRef = const std::vector<T>&;

class Triple {
public:
    enum ArchType { UnknownArch = 0, bifrost = 54, valhall = 56 };
private:
    std::string Data;
    ArchType Arch = valhall;
public:
    Triple() = default;
    explicit Triple(StringRef S, ArchType A = valhall) : Data(S.str()), Arch(A) {}
    ArchType getArch() const { return Arch; }
    const std::string& str() const { return Data; }
};

// ============================================================================
// LLVM Type System (Supports Scalar, Vector, Pointer, and Struct types)
// ============================================================================
class LLVMContext;

class Type {
public:
    enum TypeID {
        VoidTyID = 0,
        HalfTyID,
        FloatTyID,
        DoubleTyID,
        IntegerTyID,
        PointerTyID,
        FixedVectorTyID,
        StructTyID
    };
private:
    TypeID ID = VoidTyID;
    unsigned BitWidth = 0;
    unsigned NumElements = 1;
    unsigned AddressSpace = 0;
    Type* ElementType = nullptr;

public:
    Type(TypeID tid, unsigned bw = 0, unsigned ne = 1, Type* elem = nullptr, unsigned addrSpace = 0)
        : ID(tid), BitWidth(bw), NumElements(ne), AddressSpace(addrSpace), ElementType(elem) {}

    TypeID getTypeID() const { return ID; }
    bool isVoidTy() const { return ID == VoidTyID; }
    bool isHalfTy() const { return ID == HalfTyID; }
    bool isFloatTy() const { return ID == FloatTyID; }
    bool isFloatingPointTy() const { return ID == HalfTyID || ID == FloatTyID || ID == DoubleTyID; }
    bool isIntegerTy() const { return ID == IntegerTyID; }
    bool isIntegerTy(unsigned W) const { return ID == IntegerTyID && BitWidth == W; }
    bool isPointerTy() const { return ID == PointerTyID; }
    bool isVectorTy() const { return ID == FixedVectorTyID && NumElements > 1; }
    unsigned getNumElements() const { return isVectorTy() ? NumElements : 1; }
    unsigned getPointerAddressSpace() const { return AddressSpace; }
    Type* getElementType() const { return ElementType ? ElementType : const_cast<Type*>(this); }
    Type* getScalarType() const { return isVectorTy() && ElementType ? ElementType->getScalarType() : const_cast<Type*>(this); }
    unsigned getScalarSizeInBits() const {
        if (isVectorTy() && ElementType) return ElementType->getScalarSizeInBits();
        return BitWidth;
    }
    unsigned getPrimitiveSizeInBits() const {
        return getScalarSizeInBits() * getNumElements();
    }
    std::string str() const {
        switch (ID) {
            case VoidTyID: return "void";
            case HalfTyID: return "half";
            case FloatTyID: return "float";
            case DoubleTyID: return "double";
            case IntegerTyID: return "i" + std::to_string(BitWidth);
            case PointerTyID:
                return (ElementType ? ElementType->str() : "i8") +
                       (AddressSpace ? (" addrspace(" + std::to_string(AddressSpace) + ")*") : "*");
            case FixedVectorTyID:
                return "<" + std::to_string(NumElements) + " x " + (ElementType ? ElementType->str() : "float") + ">";
            case StructTyID: return "struct";
        }
        return "unknown";
    }

    static Type* getVoidTy(LLVMContext& C);
    static Type* getHalfTy(LLVMContext& C);
    static Type* getFloatTy(LLVMContext& C);
    static Type* getInt1Ty(LLVMContext& C);
    static Type* getInt8Ty(LLVMContext& C);
    static Type* getInt16Ty(LLVMContext& C);
    static Type* getInt32Ty(LLVMContext& C);
    static Type* getInt64Ty(LLVMContext& C);
    static Type* getIntNTy(LLVMContext& C, unsigned N);
    static Type* getVectorTy(Type* ElemTy, unsigned NumElems);
    static Type* getPointerTy(Type* ElemTy, unsigned AddrSpace = 0);
};

class LLVMContext {
public:
    std::map<std::string, uint32_t> MetadataIDs;
    std::vector<std::unique_ptr<Type>> OwnedTypes;
    Type VoidTy{Type::VoidTyID, 0};
    Type HalfTy{Type::HalfTyID, 16};
    Type FloatTy{Type::FloatTyID, 32};
    Type Int1Ty{Type::IntegerTyID, 1};
    Type Int8Ty{Type::IntegerTyID, 8};
    Type Int16Ty{Type::IntegerTyID, 16};
    Type Int32Ty{Type::IntegerTyID, 32};
    Type Int64Ty{Type::IntegerTyID, 64};

    LLVMContext() = default;

    Type* getOrCreateVectorTy(Type* Elem, unsigned Count) {
        if (Count <= 1) return Elem;
        for (auto& T : OwnedTypes) {
            if (T->isVectorTy() && T->getElementType() == Elem && T->getNumElements() == Count)
                return T.get();
        }
        OwnedTypes.push_back(std::make_unique<Type>(Type::FixedVectorTyID, Elem->getScalarSizeInBits(), Count, Elem));
        return OwnedTypes.back().get();
    }

    Type* getOrCreatePointerTy(Type* Elem, unsigned AS) {
        for (auto& T : OwnedTypes) {
            if (T->isPointerTy() && T->getElementType() == Elem && T->getPointerAddressSpace() == AS)
                return T.get();
        }
        OwnedTypes.push_back(std::make_unique<Type>(Type::PointerTyID, 64, 1, Elem, AS));
        return OwnedTypes.back().get();
    }
};

inline Type* Type::getVoidTy(LLVMContext& C)  { return &C.VoidTy; }
inline Type* Type::getHalfTy(LLVMContext& C)  { return &C.HalfTy; }
inline Type* Type::getFloatTy(LLVMContext& C) { return &C.FloatTy; }
inline Type* Type::getInt1Ty(LLVMContext& C)  { return &C.Int1Ty; }
inline Type* Type::getInt8Ty(LLVMContext& C)  { return &C.Int8Ty; }
inline Type* Type::getInt16Ty(LLVMContext& C) { return &C.Int16Ty; }
inline Type* Type::getInt32Ty(LLVMContext& C) { return &C.Int32Ty; }
inline Type* Type::getInt64Ty(LLVMContext& C) { return &C.Int64Ty; }
inline Type* Type::getIntNTy(LLVMContext& C, unsigned N) {
    if (N == 1) return &C.Int1Ty;
    if (N == 8) return &C.Int8Ty;
    if (N == 16) return &C.Int16Ty;
    if (N == 64) return &C.Int64Ty;
    return &C.Int32Ty;
}
inline Type* Type::getVectorTy(Type* ElemTy, unsigned NumElems) {
    if (!ElemTy || NumElems <= 1) return ElemTy;
    // Use static pool for convenience when LLVMContext isn't passed directly
    static std::vector<std::unique_ptr<Type>> VecPool;
    for (auto& T : VecPool) {
        if (T->getElementType() == ElemTy && T->getNumElements() == NumElems) return T.get();
    }
    VecPool.push_back(std::make_unique<Type>(Type::FixedVectorTyID, ElemTy->getScalarSizeInBits(), NumElems, ElemTy));
    return VecPool.back().get();
}
inline Type* Type::getPointerTy(Type* ElemTy, unsigned AddrSpace) {
    static std::vector<std::unique_ptr<Type>> PtrPool;
    for (auto& T : PtrPool) {
        if (T->getElementType() == ElemTy && T->getPointerAddressSpace() == AddrSpace) return T.get();
    }
    PtrPool.push_back(std::make_unique<Type>(Type::PointerTyID, 64, 1, ElemTy, AddrSpace));
    return PtrPool.back().get();
}

class MDNode {
public:
    std::string Tag;
    std::vector<std::string> Values;
    explicit MDNode(std::string T = "", std::vector<std::string> V = {})
        : Tag(std::move(T)), Values(std::move(V)) {}
};

class NamedMDNode {
    std::string Name;
    std::vector<std::unique_ptr<MDNode>> Operands;
public:
    explicit NamedMDNode(std::string N) : Name(std::move(N)) {}
    const std::string& getName() const { return Name; }
    unsigned getNumOperands() const { return static_cast<unsigned>(Operands.size()); }
    MDNode* getOperand(unsigned I) const { return Operands[I].get(); }
    void addOperand(std::unique_ptr<MDNode> M) { Operands.push_back(std::move(M)); }
};

class Instruction;

// ============================================================================
// Value & Use-Def Tracking (Supports real RAUW, Constant Folding, Scalarization)
// ============================================================================
class Value {
protected:
    std::string Name;
    Type* VTy = nullptr;
    std::map<std::string, std::shared_ptr<MDNode>> AttachedMD;
    std::vector<Instruction*> Users;
public:
    bool IsConstant = false;
    bool IsUndef = false;
    double ConstFP = 0.0;
    int64_t ConstInt = 0;
    std::vector<Value*> ConstVecElems;

    explicit Value(std::string N = "", Type* T = nullptr) : Name(std::move(N)), VTy(T) {}
    virtual ~Value() = default;

    StringRef getName() const { return Name; }
    void setName(StringRef N) { Name = N.str(); }
    Type* getType() const { return VTy; }
    void setType(Type* T) { VTy = T; }

    MDNode* getMetadata(StringRef Kind) const {
        auto it = AttachedMD.find(Kind.str());
        return it != AttachedMD.end() ? it->second.get() : nullptr;
    }
    void setMetadata(StringRef Kind, std::shared_ptr<MDNode> Node) {
        AttachedMD[Kind.str()] = std::move(Node);
    }
    void setMetadataTag(StringRef Kind, const std::string& Val = "") {
        AttachedMD[Kind.str()] = std::make_shared<MDNode>(Kind.str(), std::vector<std::string>{Val});
    }
    const std::map<std::string, std::shared_ptr<MDNode>>& getAllMetadata() const { return AttachedMD; }

    void addUser(Instruction* U) {
        if (U && std::find(Users.begin(), Users.end(), U) == Users.end()) {
            Users.push_back(U);
        }
    }
    void removeUser(Instruction* U) {
        Users.erase(std::remove(Users.begin(), Users.end(), U), Users.end());
    }
    const std::vector<Instruction*>& users() const { return Users; }
    bool use_empty() const { return Users.empty(); }
    size_t getNumUses() const { return Users.size(); }

    void doRAUW(Value* NewVal);
    void replaceAllUsesWith(Value* NewVal) { doRAUW(NewVal); }

    std::string getRefStr() const {
        if (IsUndef) return "undef";
        if (IsConstant) {
            if (!ConstVecElems.empty()) {
                std::ostringstream oss;
                oss << "<";
                for (size_t i = 0; i < ConstVecElems.size(); ++i) {
                    if (i) oss << ", ";
                    if (ConstVecElems[i]->getType()) oss << ConstVecElems[i]->getType()->str() << " ";
                    oss << ConstVecElems[i]->getRefStr();
                }
                oss << ">";
                return oss.str();
            }
            if (VTy && VTy->isFloatingPointTy()) {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(4) << ConstFP;
                return oss.str();
            }
            return std::to_string(ConstInt);
        }
        return "%" + Name;
    }
};

class BasicBlock;

class Instruction : public Value {
public:
    BasicBlock* Parent = nullptr;
    std::string OpcodeName;
    std::string IntrinsicName;
    uint32_t IntrinsicID = 0;
    bool FastMathContract = false;
    bool FastMathNNan = false;
    bool FastMathNInf = false;
    bool NoSignedWrap = false;
    bool IsExact = false;
    bool IsVolatile = false;
    uint32_t Alignment = 4;
    std::string CmpPredicate; // e.g., "olt", "ogt", "eq", "slt"
    std::vector<int> ShuffleMask;
    std::vector<std::pair<BasicBlock*, Value*>> PhiIncoming;
    std::vector<Value*> Operands;
    int32_t ByteOffset = 0; // For load/store/gep/ld.var/ld.uni

    explicit Instruction(std::string Op, std::string N = "", Type* T = nullptr)
        : Value(std::move(N), T), OpcodeName(std::move(Op)) {}

    ~Instruction() override = default;

    void addOperand(Value* V) {
        Operands.push_back(V);
        if (V) V->addUser(this);
    }

    void setOperand(size_t Idx, Value* NewV) {
        if (Idx >= Operands.size()) Operands.resize(Idx + 1, nullptr);
        if (Operands[Idx]) {
            // Only remove user if no other operand slot uses the same Value*
            Value* OldV = Operands[Idx];
            Operands[Idx] = NewV;
            bool StillUsed = false;
            for (Value* Op : Operands) {
                if (Op == OldV) { StillUsed = true; break; }
            }
            if (!StillUsed) OldV->removeUser(this);
        } else {
            Operands[Idx] = NewV;
        }
        if (NewV) NewV->addUser(this);
    }

    unsigned getNumOperands() const { return static_cast<unsigned>(Operands.size()); }
    Value* getOperand(unsigned Idx) const { return Idx < Operands.size() ? Operands[Idx] : nullptr; }

    bool isAssociative() const {
        return OpcodeName == "fadd" || OpcodeName == "fmul" || OpcodeName == "add" || OpcodeName == "mul" ||
               OpcodeName == "and" || OpcodeName == "or" || OpcodeName == "xor";
    }
    bool isBinaryOp() const {
        return OpcodeName == "fadd" || OpcodeName == "fsub" || OpcodeName == "fmul" || OpcodeName == "fdiv" ||
               OpcodeName == "add"  || OpcodeName == "sub"  || OpcodeName == "mul"  ||
               OpcodeName == "and"  || OpcodeName == "or"   || OpcodeName == "xor"  ||
               OpcodeName == "shl"  || OpcodeName == "lshr" || OpcodeName == "ashr";
    }
    bool isCast() const {
        return OpcodeName == "fptrunc" || OpcodeName == "fpext"  || OpcodeName == "fptosi" ||
               OpcodeName == "fptoui"  || OpcodeName == "sitofp" || OpcodeName == "uitofp" ||
               OpcodeName == "zext"    || OpcodeName == "sext"   || OpcodeName == "trunc"  ||
               OpcodeName == "bitcast";
    }
    bool isTerminator() const {
        return OpcodeName == "ret" || OpcodeName == "br" || OpcodeName == "condbr" || OpcodeName == "unreachable";
    }
    bool mayWriteToMemory() const {
        return OpcodeName == "store" ||
               IntrinsicName.find("st.") != std::string::npos ||
               IntrinsicName.find("blend") != std::string::npos ||
               IntrinsicName.find("barrier") != std::string::npos ||
               IntrinsicName.find("discard") != std::string::npos ||
               IntrinsicName.find("atomic") != std::string::npos ||
               IntrinsicName.find("zs_emit") != std::string::npos ||
               IntrinsicName.find("2767") != std::string::npos ||
               IntrinsicName.find("2826") != std::string::npos ||
               IntrinsicName.find("2827") != std::string::npos ||
               IntrinsicName.find("2479") != std::string::npos;
    }
    bool mayHaveSideEffects() const {
        return isTerminator() || mayWriteToMemory();
    }
    bool isTriviallyDead() const {
        return !mayHaveSideEffects() && use_empty();
    }

    void copyMetadataFrom(const Instruction& Other) {
        for (const auto& kv : Other.getAllMetadata()) {
            setMetadata(kv.first, kv.second);
        }
        FastMathContract = Other.FastMathContract;
        FastMathNNan = Other.FastMathNNan;
        FastMathNInf = Other.FastMathNInf;
        NoSignedWrap = Other.NoSignedWrap;
        IsExact = Other.IsExact;
    }

    std::string print() const {
        std::ostringstream oss;
        if (VTy && !VTy->isVoidTy() && !Name.empty()) {
            oss << "%" << Name << " = ";
        }
        oss << OpcodeName;
        if (FastMathContract) oss << " contract";
        if (FastMathNNan) oss << " nnan";
        if (NoSignedWrap) oss << " nsw";
        if (IsExact) oss << " exact";
        if (!CmpPredicate.empty()) oss << " " << CmpPredicate;
        if (VTy && !VTy->isVoidTy()) oss << " " << VTy->str();
        if (!IntrinsicName.empty()) oss << " @" << IntrinsicName;
        for (size_t i = 0; i < Operands.size(); ++i) {
            oss << (i == 0 ? " " : ", ");
            if (Operands[i]) oss << Operands[i]->getRefStr();
            else oss << "null";
        }
        if (!ShuffleMask.empty()) {
            oss << ", mask=[";
            for (size_t i = 0; i < ShuffleMask.size(); ++i) {
                if (i) oss << ",";
                oss << ShuffleMask[i];
            }
            oss << "]";
        }
        if (ByteOffset != 0) {
            oss << " [offset=" << ByteOffset << "]";
        }
        for (const auto& kv : getAllMetadata()) {
            oss << " !" << kv.first;
        }
        return oss.str();
    }
};

inline void Value::doRAUW(Value* NewVal) {
    if (!NewVal || NewVal == this) return;
    auto UsersCopy = Users;
    for (Instruction* U : UsersCopy) {
        if (!U) continue;
        for (size_t i = 0; i < U->Operands.size(); ++i) {
            if (U->Operands[i] == this) {
                U->setOperand(i, NewVal);
            }
        }
        for (auto& inc : U->PhiIncoming) {
            if (inc.second == this) inc.second = NewVal;
        }
    }
    Users.clear();
}

class BasicBlock : public Value {
public:
    std::vector<std::unique_ptr<Instruction>> InstList;
    std::vector<BasicBlock*> Successors;
    std::vector<BasicBlock*> Predecessors;

    explicit BasicBlock(std::string N = "entry") : Value(std::move(N)) {}

    Instruction* getTerminator() const {
        return InstList.empty() ? nullptr : InstList.back().get();
    }

    Instruction* appendInst(std::unique_ptr<Instruction> I) {
        I->Parent = this;
        Instruction* Ptr = I.get();
        InstList.push_back(std::move(I));
        return Ptr;
    }

    Instruction* insertBeforeTerminator(std::unique_ptr<Instruction> I) {
        I->Parent = this;
        Instruction* Ptr = I.get();
        if (!InstList.empty() && InstList.back()->isTerminator()) {
            InstList.insert(InstList.end() - 1, std::move(I));
        } else {
            InstList.push_back(std::move(I));
        }
        return Ptr;
    }

    Instruction* insertBefore(Instruction* BeforeInst, std::unique_ptr<Instruction> I) {
        I->Parent = this;
        Instruction* Ptr = I.get();
        for (auto it = InstList.begin(); it != InstList.end(); ++it) {
            if (it->get() == BeforeInst) {
                InstList.insert(it, std::move(I));
                return Ptr;
            }
        }
        return insertBeforeTerminator(std::move(I));
    }

    void eraseInstruction(Instruction* I) {
        for (auto it = InstList.begin(); it != InstList.end(); ++it) {
            if (it->get() == I) {
                for (Value* Op : (*it)->Operands) {
                    if (Op) Op->removeUser(I);
                }
                InstList.erase(it);
                return;
            }
        }
    }
};

// ============================================================================
// Valhall Machine IR (MIR), Clauses, Scoreboard Slots & Modifiers
// ============================================================================
class MachineOperand {
public:
    enum MachineOperandType { MO_Register, MO_Immediate, MO_FPImmediate, MO_FAU, MO_FrameIndex, MO_Metadata };
    MachineOperandType Kind = MO_Register;
    uint32_t RegNum = 0;      // >= 100 = Virtual Reg (%vreg), < 64 = Physical Reg (R0..R63)
    uint32_t SubReg = 0;      // 0 = whole, 1..4 = lane .x/.y/.z/.w or .h0/.h1
    int64_t ImmVal = 0;
    double FPImmVal = 0.0;
    uint32_t FAUSlot = 0;
    bool IsDef = false;
    bool IsKill = false;
    bool IsImplicit = false;
    bool NegMod = false;      // Valhall .neg input modifier
    bool AbsMod = false;      // Valhall .abs input modifier
    bool WidenMod = false;    // Valhall .h0/.h1 widen modifier
    std::string SwizzleStr;   // e.g. ".xyzw", ".xxxx"

    static MachineOperand CreateReg(uint32_t R, bool Def = false, bool Imp = false, uint32_t Sub = 0) {
        MachineOperand MO;
        MO.Kind = MO_Register;
        MO.RegNum = R;
        MO.IsDef = Def;
        MO.IsImplicit = Imp;
        MO.SubReg = Sub;
        return MO;
    }
    static MachineOperand CreateImm(int64_t V) {
        MachineOperand MO;
        MO.Kind = MO_Immediate;
        MO.ImmVal = V;
        return MO;
    }
    static MachineOperand CreateFPImm(double V) {
        MachineOperand MO;
        MO.Kind = MO_FPImmediate;
        MO.FPImmVal = V;
        return MO;
    }
    static MachineOperand CreateFAU(uint32_t Slot, int64_t Offset = 0) {
        MachineOperand MO;
        MO.Kind = MO_FAU;
        MO.FAUSlot = Slot;
        MO.ImmVal = Offset;
        return MO;
    }
    static MachineOperand CreateFI(int64_t FrameIdx) {
        MachineOperand MO;
        MO.Kind = MO_FrameIndex;
        MO.ImmVal = FrameIdx;
        return MO;
    }

    bool isIdenticalTo(const MachineOperand& Other) const {
        return Kind == Other.Kind && RegNum == Other.RegNum && SubReg == Other.SubReg &&
               ImmVal == Other.ImmVal && std::abs(FPImmVal - Other.FPImmVal) < 1e-9 &&
               FAUSlot == Other.FAUSlot && NegMod == Other.NegMod && AbsMod == Other.AbsMod;
    }

    std::string print() const {
        std::ostringstream oss;
        if (NegMod) oss << "-";
        if (AbsMod) oss << "|";
        switch (Kind) {
            case MO_Register:
                if (RegNum >= 100) oss << "%vreg" << (RegNum - 100);
                else oss << "R" << RegNum;
                if (SubReg > 0) oss << ".c" << (SubReg - 1);
                if (!SwizzleStr.empty()) oss << SwizzleStr;
                if (WidenMod) oss << ".widen";
                break;
            case MO_Immediate:
                oss << "#" << ImmVal;
                break;
            case MO_FPImmediate:
                oss << "#" << std::fixed << std::setprecision(4) << FPImmVal;
                break;
            case MO_FAU:
                oss << "FAU[slot=" << FAUSlot << ",off=" << ImmVal << "]";
                break;
            case MO_FrameIndex:
                oss << "FI[" << ImmVal << "]";
                break;
            case MO_Metadata:
                oss << "!md";
                break;
        }
        if (AbsMod) oss << "|";
        if (IsKill) oss << "<kill>";
        return oss.str();
    }
};

class MachineInstr {
public:
    uint32_t Opcode = 0;
    std::string Mnemonic;
    std::string Comment;
    std::vector<MachineOperand> Operands;
    uint64_t ModifierBits = 0;
    std::string ClampMod;      // "", ".clamp_0_1", ".clamp_m1_1", ".clamp_0_inf"
    std::string UpdateModeMod; // "", ".store", ".retrieve", ".Helper"
    int8_t AssignedDepSlot = -1;
    uint8_t WaitMask = 0;
    uint32_t ClauseID = 0;
    uint64_t EncodedMachineWord = 0;
    bool ForceModifier = false;
    bool IsMessagePassing = false;

    explicit MachineInstr(uint32_t Op = 0, std::string M = "NOP")
        : Opcode(Op), Mnemonic(std::move(M)) {}
    unsigned getNumExplicitOperands() const { return static_cast<unsigned>(Operands.size()); }
    void addOperand(const MachineOperand& MO) { Operands.push_back(MO); }

    std::string print() const {
        std::ostringstream oss;
        oss << Mnemonic << ClampMod << UpdateModeMod;
        if (ForceModifier) oss << ".force";
        if (AssignedDepSlot >= 0) oss << ".slot" << static_cast<int>(AssignedDepSlot);
        if (WaitMask != 0) {
            if (WaitMask == 0xFFu) {
                oss << ".wait";
            } else {
                oss << ".wait";
                for (int b = 0; b < 8; ++b) {
                    if (WaitMask & (1u << b)) oss << b;
                }
            }
        }
        for (size_t i = 0; i < Operands.size(); ++i) {
            oss << (i == 0 ? " " : ", ") << Operands[i].print();
        }
        return oss.str();
    }
};

struct ValhallClause {
    uint32_t ClauseID = 0;
    std::string ClauseType; // "ALU", "LOAD_STORE", "TEXTURE", "VARYING", "BLEND", "BRANCH"
    uint8_t WaitMask = 0;
    int8_t DepSlot = -1;
    std::vector<MachineInstr*> Instructions;
};

class MachineBasicBlock {
public:
    int Number = 0;
    std::string Name;
    std::vector<std::unique_ptr<MachineInstr>> Instrs;
    std::vector<ValhallClause> Clauses;
    std::vector<MachineBasicBlock*> Successors;
    std::vector<MachineBasicBlock*> Predecessors;
    std::vector<uint32_t> LiveIns;

    explicit MachineBasicBlock(int Num = 0, std::string N = "bb")
        : Number(Num), Name(std::move(N)) {}
};

class Function;

class MachineFunction {
    Function* IRFunc = nullptr;
public:
    std::vector<std::unique_ptr<MachineBasicBlock>> Blocks;
    uint32_t NextVReg = 100;
    uint32_t NumVirtualRegs = 0;
    uint32_t NumPhysicalRegsUsed = 0;
    uint8_t RegMode = 32; // 32 (full occupancy) or 64 (half occupancy)
    uint32_t AllocatedFAUSlots = 0;
    uint32_t StackSize = 0;
    bool NeedsStackPointer = false;
    bool ShouldSkip = false;
    bool IsConverged = false;
    bool ReferenceR55p0 = true;
    bool DenormFTZ32 = false;
    bool EmitBisect = false;
    bool HasControlBarrier = false;
    bool HasSubgroupOps = false;
    uint32_t SpirvVersion = 0x00010500u;
    uint32_t SpirvByteSize = 0;
    uint32_t SpirvHash = 0;
    uint32_t OutputVertices = 0;
    uint32_t InputPrimMode = 0;
    std::vector<uint64_t> EmittedBinaryWords;
    std::vector<std::string> EmittedAssemblyLines;

    explicit MachineFunction(Function* F = nullptr) : IRFunc(F) {}
    Function* getFunction() const { return IRFunc; }

    uint32_t createVirtualRegister() {
        NumVirtualRegs++;
        return NextVReg++;
    }

    MachineBasicBlock* CreateMachineBasicBlock(const std::string& N = "mbb") {
        auto MBB = std::make_unique<MachineBasicBlock>(static_cast<int>(Blocks.size()), N);
        MachineBasicBlock* Ptr = MBB.get();
        Blocks.push_back(std::move(MBB));
        return Ptr;
    }
};

class Module;

class Function : public Value {
    Module* Parent = nullptr;
    bool Declaration = false;
    std::unique_ptr<MachineFunction> MF;
    uint32_t TmpCounter = 0;
public:
    std::vector<std::unique_ptr<BasicBlock>> Blocks;
    std::vector<std::unique_ptr<Value>>OwnedValues; // Constants & arguments owned by function
    std::string StageKind = "fragment"; // vertex, fragment, compute, etc.
    bool IsPilotShader = false;
    bool IsPositionShader = false;
    bool IsAttributeShader = false;
    bool ReferenceR55p0 = true;
    bool DenormFTZ32 = false;
    bool EmitBisect = false;
    bool HasControlBarrier = false;
    bool HasSubgroupOps = false;
    uint32_t SpirvVersion = 0x00010500u;
    uint32_t SpirvByteSize = 0;
    uint32_t SpirvHash = 0;
    uint32_t OutputVertices = 0;
    uint32_t InputPrimMode = 0;

    Function(std::string N, Module* M, bool Decl = false)
        : Value(std::move(N)), Parent(M), Declaration(Decl) {
        if (!Declaration) {
            MF = std::make_unique<MachineFunction>(this);
        }
    }
    ~Function() override {
        for (auto& BB : Blocks) {
            if (BB) {
                for (auto& I : BB->InstList) {
                    if (I) I->Operands.clear();
                }
            }
        }
    }
    Module* getParent() const { return Parent; }
    bool isDeclaration() const { return Declaration; }
    MachineFunction& getMachineFunction() {
        if (!MF) MF = std::make_unique<MachineFunction>(this);
        MF->ReferenceR55p0 = ReferenceR55p0;
        MF->DenormFTZ32 = DenormFTZ32;
        MF->SpirvVersion = SpirvVersion;
        return *MF;
    }

    std::string nextName(const std::string& Prefix) {
        return Prefix + "." + std::to_string(TmpCounter++);
    }

    BasicBlock* createBasicBlock(const std::string& BBName) {
        auto BB = std::make_unique<BasicBlock>(BBName);
        BasicBlock* Ptr = BB.get();
        Blocks.push_back(std::move(BB));
        return Ptr;
    }

    Value* getOrCreateConstFloat(double Val, Type* Ty) {
        auto V = std::make_unique<Value>("", Ty);
        V->IsConstant = true;
        V->ConstFP = Val;
        Value* Ptr = V.get();
        OwnedValues.push_back(std::move(V));
        return Ptr;
    }

    Value* getOrCreateConstInt(int64_t Val, Type* Ty) {
        auto V = std::make_unique<Value>("", Ty);
        V->IsConstant = true;
        V->ConstInt = Val;
        Value* Ptr = V.get();
        OwnedValues.push_back(std::move(V));
        return Ptr;
    }

    Value* getOrCreateUndef(Type* Ty) {
        auto V = std::make_unique<Value>("undef", Ty);
        V->IsUndef = true;
        Value* Ptr = V.get();
        OwnedValues.push_back(std::move(V));
        return Ptr;
    }

    std::string printIR() const {
        std::ostringstream oss;
        oss << "define void @" << Name << "() /* stage=" << StageKind << " */ {\n";
        for (const auto& BB : Blocks) {
            oss << BB->getName().str() << ":\n";
            for (const auto& I : BB->InstList) {
                oss << "  " << I->print() << "\n";
            }
        }
        oss << "}\n";
        return oss.str();
    }
};

class GlobalVariable : public Value {
public:
    unsigned AddressSpace = 0; // 3 = WLS (Workgroup Local Storage), 5 = TLS
    uint32_t SizeInBytes = 0;
    uint32_t Alignment = 4;
    uint32_t AllocatedOffset = 0;
    GlobalVariable(std::string N, unsigned AS, uint32_t Sz, uint32_t Align = 4)
        : Value(std::move(N)), AddressSpace(AS), SizeInBytes(Sz), Alignment(Align) {}
};

class Module {
    std::string ModuleID;
    LLVMContext& Context;
    Triple TargetTriple;
public:
    std::vector<std::unique_ptr<Function>> Functions;
    std::vector<std::unique_ptr<GlobalVariable>> Globals;
    std::map<std::string, std::unique_ptr<NamedMDNode>> NamedMetadata;
    std::map<std::string, uint64_t> StaticInstrCounters;

    bool EmitBisect = false;
    bool HasControlBarrier = false;
    bool HasSubgroupOps = false;
    Module(StringRef ID, LLVMContext& C) : ModuleID(ID.str()), Context(C) {}
    LLVMContext& getContext() const { return Context; }
    const std::string& getName() const { return ModuleID; }
    const Triple& getTargetTriple() const { return TargetTriple; }
    void setTargetTriple(const Triple& T) { TargetTriple = T; }

    NamedMDNode* getNamedMetadata(StringRef Name) const {
        auto it = NamedMetadata.find(Name.str());
        return it != NamedMetadata.end() ? it->second.get() : nullptr;
    }
    NamedMDNode* getOrInsertNamedMetadata(StringRef Name) {
        auto& ptr = NamedMetadata[Name.str()];
        if (!ptr) ptr = std::make_unique<NamedMDNode>(Name.str());
        return ptr.get();
    }
    Function* getFunction(StringRef Name) const {
        for (const auto& F : Functions) {
            if (F->getName() == Name) return F.get();
        }
        return nullptr;
    }
    Function* createFunction(const std::string& Name, bool IsDecl = false) {
        auto F = std::make_unique<Function>(Name, this, IsDecl);
        Function* Ptr = F.get();
        Functions.push_back(std::move(F));
        return Ptr;
    }
};

// ============================================================================
// Legacy Pass Hierarchy (Matches libGLES_mali.so vtable slots)
// ============================================================================
class AnalysisUsage {
    bool PreservesAll = false;
    bool PreservesCFG = false;
    std::vector<PassID> Required;
    std::vector<PassID> Preserved;
public:
    void setPreservesAll() { PreservesAll = true; }
    void setPreservesCFG() { PreservesCFG = true; }
    void addRequiredID(PassID ID) { Required.push_back(ID); }
    void addPreservedID(PassID ID) { Preserved.push_back(ID); }
    const std::vector<PassID>& getRequired() const { return Required; }
};

namespace Mali { class MaliAnalysisResolver; }

enum PassKind {
    PT_BasicBlock,
    PT_Region,
    PT_Loop,
    PT_Function,
    PT_CallGraphSCC,
    PT_Module,
    PT_PassManager
};

class Pass {
    Mali::MaliAnalysisResolver* Resolver = nullptr;
    PassID PID;
    PassKind Kind;
public:
    explicit Pass(PassKind K, char& IDRef) : PID(&IDRef), Kind(K) {}
    virtual ~Pass() = default;
    PassKind getPassKind() const { return Kind; }
    PassID getPassID() const { return PID; }
    void setResolver(Mali::MaliAnalysisResolver* R) { Resolver = R; }
    Mali::MaliAnalysisResolver* getResolver() const { return Resolver; }

    virtual StringRef getPassName() const { return "Anonymous Pass"; }
    virtual bool doInitialization(Module&) { return false; }
    virtual bool doFinalization(Module&) { return false; }
    virtual void getAnalysisUsage(AnalysisUsage&) const {}
    virtual void releaseMemory() {}
    virtual void* getAdjustedAnalysisPointer(PassID) { return this; }
};

class ModulePass : public Pass {
public:
    explicit ModulePass(char& IDRef) : Pass(PT_Module, IDRef) {}
    virtual bool runOnModule(Module& M) = 0;
};

class FunctionPass : public Pass {
public:
    explicit FunctionPass(char& IDRef) : Pass(PT_Function, IDRef) {}
    virtual bool runOnFunction(Function& F) = 0;
};

class MachineFunctionPass : public FunctionPass {
public:
    explicit MachineFunctionPass(char& IDRef) : FunctionPass(IDRef) {}
    bool runOnFunction(Function& F) override {
        if (F.isDeclaration()) return false;
        MachineFunction& MF = F.getMachineFunction();
        if (MF.ShouldSkip) return false;
        return runOnMachineFunction(MF);
    }
    virtual bool runOnMachineFunction(MachineFunction& MF) = 0;
};

class ImmutablePass : public ModulePass {
public:
    explicit ImmutablePass(char& IDRef) : ModulePass(IDRef) {}
    bool runOnModule(Module&) override { return false; }
};

// ============================================================================
// New Pass Manager (NewPM) Hierarchy (Used inside DummyModulePass::runOnModule)
// ============================================================================
class PreservedAnalyses {
    bool All = false;
public:
    static PreservedAnalyses all() { PreservedAnalyses P; P.All = true; return P; }
    static PreservedAnalyses none() { return PreservedAnalyses(); }
    bool areAllPreserved() const { return All; }
};

class Loop {
public:
    BasicBlock* Header = nullptr;
    uint32_t TripCountHint = 4;
    bool IsRotated = false;
    bool IsSimplified = true;
    explicit Loop(BasicBlock* H = nullptr) : Header(H) {}
};

struct LoopStandardAnalysisResults {};
struct LPMUpdater {};

template <typename IRUnitT, typename... ExtraArgTs>
class AnalysisManager {
public:
    struct Invalidator {};
    std::vector<std::string> RegisteredAnalyses;
    void registerPass(std::string Name) { RegisteredAnalyses.push_back(std::move(Name)); }
};

using LoopAnalysisManager = AnalysisManager<Loop, LoopStandardAnalysisResults&>;
using FunctionAnalysisManager = AnalysisManager<Function>;
using ModuleAnalysisManager = AnalysisManager<Module>;

template <typename DerivedT>
struct PassInfoMixin {
    static StringRef name() { return "NewPMPass"; }
};

namespace detail {
template <typename IRUnitT, typename AnalysisManagerT, typename... ExtraArgTs>
struct PassConcept {
    virtual ~PassConcept() = default;
    virtual PreservedAnalyses run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) = 0;
    virtual StringRef name() const = 0;
};

template <typename IRUnitT, typename PassT, typename PreservedAnalysesT, typename AnalysisManagerT, typename... ExtraArgTs>
struct PassModel : PassConcept<IRUnitT, AnalysisManagerT, ExtraArgTs...> {
    PassT Pass;
    explicit PassModel(PassT P) : Pass(std::move(P)) {}
    PreservedAnalysesT run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) override {
        return Pass.run(IR, AM, ExtraArgs...);
    }
    StringRef name() const override { return PassT::name(); }
};
} // namespace detail

template <typename IRUnitT, typename AnalysisManagerT = AnalysisManager<IRUnitT>, typename... ExtraArgTs>
class PassManager : public PassInfoMixin<PassManager<IRUnitT, AnalysisManagerT, ExtraArgTs...>> {
    std::vector<std::unique_ptr<detail::PassConcept<IRUnitT, AnalysisManagerT, ExtraArgTs...>>> Passes;
    std::vector<std::string> ExecutionTrace;
public:
    PassManager() = default;
    PassManager(PassManager&&) noexcept = default;
    PassManager& operator=(PassManager&&) noexcept = default;

    template <typename PassT>
    void addPass(PassT&& P) {
        using ModelT = detail::PassModel<IRUnitT, std::decay_t<PassT>, PreservedAnalyses, AnalysisManagerT, ExtraArgTs...>;
        Passes.push_back(std::make_unique<ModelT>(std::forward<PassT>(P)));
    }

    PreservedAnalyses run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) {
        for (auto& P : Passes) {
            ExecutionTrace.push_back(P->name().str());
            P->run(IR, AM, ExtraArgs...);
        }
        return PreservedAnalyses::all();
    }

    size_t size() const { return Passes.size(); }
    const std::vector<std::string>& getExecutionTrace() const { return ExecutionTrace; }
};

using ModulePassManager = PassManager<Module, ModuleAnalysisManager>;
using FunctionPassManager = PassManager<Function, FunctionAnalysisManager>;
using LoopPassManager = PassManager<Loop, LoopAnalysisManager, LoopStandardAnalysisResults&, LPMUpdater&>;

class FunctionToLoopPassAdaptor : public PassInfoMixin<FunctionToLoopPassAdaptor> {
    LoopPassManager LPM;
    bool UseMemorySSA = false;
public:
    explicit FunctionToLoopPassAdaptor(LoopPassManager&& PM, bool MemSSA = false)
        : LPM(std::move(PM)), UseMemorySSA(MemSSA) {}
    static StringRef name() { return "FunctionToLoopPassAdaptor"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager&) {
        LoopAnalysisManager LAM;
        LoopStandardAnalysisResults AR;
        LPMUpdater U;
        for (auto& BB : F.Blocks) {
            Loop L(BB.get());
            LPM.run(L, LAM, AR, U);
        }
        (void)UseMemorySSA;
        return PreservedAnalyses::all();
    }
};

inline FunctionToLoopPassAdaptor createFunctionToLoopPassAdaptor(LoopPassManager&& LPM, bool UseMemorySSA = false, bool UseBlockFrequencyInfo = false, bool DebugLogging = false) {
    (void)UseBlockFrequencyInfo;
    (void)DebugLogging;
    return FunctionToLoopPassAdaptor(std::move(LPM), UseMemorySSA);
}

class ModuleToFunctionPassAdaptor : public PassInfoMixin<ModuleToFunctionPassAdaptor> {
    FunctionPassManager FPM;
public:
    explicit ModuleToFunctionPassAdaptor(FunctionPassManager&& PM) : FPM(std::move(PM)) {}
    static StringRef name() { return "ModuleToFunctionPassAdaptor"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager&) {
        FunctionAnalysisManager FAM;
        for (auto& F : M.Functions) {
            if (!F->isDeclaration()) {
                FPM.run(*F, FAM);
            }
        }
        return PreservedAnalyses::all();
    }
};

inline ModuleToFunctionPassAdaptor createModuleToFunctionPassAdaptor(FunctionPassManager&& FPM) {
    return ModuleToFunctionPassAdaptor(std::move(FPM));
}
} // namespace llvm

#endif // USE_SYSTEM_LLVM
