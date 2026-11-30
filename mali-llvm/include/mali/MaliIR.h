#pragma once

// MaliIR.h — Clean-room Mali SSA IR data model backed by real LLVM 21 ADT/TargetParser utilities.
//
// All Mali-specific IR classes live in `namespace mali` so translation units can
// freely include real LLVM 21 IR headers (<llvm/IR/Module.h>, etc.) without ODR collisions.

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/TargetParser/Triple.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "mali/PassDebug.h"

namespace mali {

using llvm::ArrayRef;
using llvm::SmallVector;
using llvm::SmallVectorImpl;
using llvm::StringRef;
using llvm::Triple;

/// Returns true if the target triple selects the Mali Bifrost architecture.
inline bool isBifrostTriple(const Triple& TT) {
    return TT.getArchName() == "bifrost";
}

/// Returns true if the target triple selects the Mali Valhall architecture.
inline bool isValhallTriple(const Triple& TT) {
    return TT.getArchName() == "valhall";
}

class LLVMContext;
class Instruction;
class BasicBlock;
class MachineFunction;
class Module;

/// Scalar, vector, pointer, and struct type descriptor for Mali clean-room IR.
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
    Type* getScalarType() const {
        return isVectorTy() && ElementType ? ElementType->getScalarType() : const_cast<Type*>(this);
    }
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
                return "<" + std::to_string(NumElements) + " x " +
                       (ElementType ? ElementType->str() : "float") + ">";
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
    static Type* getFixedVectorTy(Type* ElemTy, unsigned NumElems);
    static Type* getPointerTy(Type* ElemTy, unsigned AddrSpace = 0);
};

/// Owns uniqued Mali IR types and metadata IDs for a compilation unit.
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
        OwnedTypes.push_back(
            std::make_unique<Type>(Type::FixedVectorTyID, Elem->getScalarSizeInBits(), Count, Elem));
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
    static std::vector<std::unique_ptr<Type>> VecPool;
    for (auto& T : VecPool) {
        if (T->getElementType() == ElemTy && T->getNumElements() == NumElems) return T.get();
    }
    VecPool.push_back(
        std::make_unique<Type>(Type::FixedVectorTyID, ElemTy->getScalarSizeInBits(), NumElems, ElemTy));
    return VecPool.back().get();
}

inline Type* Type::getFixedVectorTy(Type* ElemTy, unsigned NumElems) {
    if (!ElemTy || NumElems == 0) return ElemTy;
    if (NumElems > 1) return getVectorTy(ElemTy, NumElems);
    static std::vector<std::unique_ptr<Type>> Vec1Pool;
    for (auto& T : Vec1Pool) {
        if (T->getElementType() == ElemTy) return T.get();
    }
    Vec1Pool.push_back(
        std::make_unique<Type>(Type::FixedVectorTyID, ElemTy->getScalarSizeInBits(), 1, ElemTy));
    return Vec1Pool.back().get();
}
inline Type* Type::getPointerTy(Type* ElemTy, unsigned AddrSpace) {
    static std::vector<std::unique_ptr<Type>> PtrPool;
    for (auto& T : PtrPool) {
        if (T->getElementType() == ElemTy && T->getPointerAddressSpace() == AddrSpace) return T.get();
    }
    PtrPool.push_back(std::make_unique<Type>(Type::PointerTyID, 64, 1, ElemTy, AddrSpace));
    return PtrPool.back().get();
}

/// Tag-and-values metadata node attached to Mali IR values or named module metadata.
class MDNode {
public:
    std::string Tag;
    std::vector<std::string> Values;
    explicit MDNode(std::string T = "", std::vector<std::string> V = {})
        : Tag(std::move(T)), Values(std::move(V)) {}
};

/// Named module-level metadata container.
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

/// Base SSA value with use-def tracking, RAUW, and constant payload support.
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
    void removeMetadata(StringRef Kind) { AttachedMD.erase(Kind.str()); }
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
                bool AllZero = true;
                for (const Value* E : ConstVecElems) {
                    if (!E || !E->IsConstant) { AllZero = false; break; }
                    if (E->getType() && E->getType()->isFloatingPointTy()) {
                        if (E->ConstFP != 0.0) { AllZero = false; break; }
                    } else if (E->ConstInt != 0) {
                        AllZero = false; break;
                    }
                }
                if (AllZero) return "zeroinitializer";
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

/// SSA instruction node in Mali clean-room IR.
class Instruction : public Value {
public:
    BasicBlock* Parent = nullptr;
    std::string OpcodeName;
    std::string IntrinsicName;
    uint32_t IntrinsicID = 0;
    bool FastMathNSZ = false;
    bool FastMathContract = false;
    bool FastMathNNan = false;
    bool FastMathMaliNNan = false;
    bool FastMathNInf = false;
    bool NoUnsignedWrap = false;
    bool NoSignedWrap = false;
    bool IsExact = false;
    bool IsVolatile = false;
    uint32_t Alignment = 4;
    std::string CmpPredicate;
    std::vector<int> ShuffleMask;
    std::vector<std::pair<BasicBlock*, Value*>> PhiIncoming;
    std::vector<Value*> Operands;
    int32_t ByteOffset = 0;
    PassAttribution Attr;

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
            Value* OldV = Operands[Idx];
            Operands[Idx] = NewV;
            bool StillUsed = false;
            for (Value* Op : Operands) {
                if (Op == OldV) {
                    StillUsed = true;
                    break;
                }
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
               OpcodeName == "add" || OpcodeName == "sub" || OpcodeName == "mul" ||
               OpcodeName == "and" || OpcodeName == "or" || OpcodeName == "xor" ||
               OpcodeName == "shl" || OpcodeName == "lshr" || OpcodeName == "ashr";
    }
    bool isCast() const {
        return OpcodeName == "fptrunc" || OpcodeName == "fpext" || OpcodeName == "fptosi" ||
               OpcodeName == "fptoui" || OpcodeName == "sitofp" || OpcodeName == "uitofp" ||
               OpcodeName == "zext" || OpcodeName == "sext" || OpcodeName == "trunc" ||
               OpcodeName == "bitcast" || OpcodeName == "inttoptr" || OpcodeName == "ptrtoint";
    }
    bool isTerminator() const {
        return OpcodeName == "ret" || OpcodeName == "br" || OpcodeName == "condbr" ||
               OpcodeName == "unreachable";
    }
    bool mayWriteToMemory() const {
        return OpcodeName == "store" || OpcodeName == "atomicrmw" || OpcodeName == "cmpxchg" ||
               IntrinsicName.find(".st.") != std::string::npos ||
               IntrinsicName.find("blend") != std::string::npos ||
               IntrinsicName.find("barrier") != std::string::npos ||
               IntrinsicName.find("discard") != std::string::npos ||
               IntrinsicName.find("atomic") != std::string::npos ||
               IntrinsicName.find("zs_emit") != std::string::npos ||
               IntrinsicName.find("2767") != std::string::npos ||
               IntrinsicName.find("2826") != std::string::npos ||
               IntrinsicName.find("2827") != std::string::npos ||
               IntrinsicName.find("2479") != std::string::npos ||
               IntrinsicName.find("2508") != std::string::npos ||
               IntrinsicName.find("discard") != std::string::npos ||
               IntrinsicName.find("atest") != std::string::npos;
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
        FastMathNSZ = Other.FastMathNSZ;
        FastMathContract = Other.FastMathContract;
        FastMathNNan = Other.FastMathNNan;
        FastMathMaliNNan = Other.FastMathMaliNNan;
        FastMathNInf = Other.FastMathNInf;
        NoSignedWrap = Other.NoSignedWrap;
        IsExact = Other.IsExact;
    }

    std::string print(bool IncludeAttr = false) const;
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

/// Basic block containing an ordered list of Mali IR instructions and CFG edges.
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

inline std::string Instruction::print(bool IncludeAttr) const {
        std::ostringstream oss;
        if (VTy && !VTy->isVoidTy() && !Name.empty()) {
            oss << "%" << Name << " = ";
        }
        if (OpcodeName == "condbr" && Operands.size() >= 3) {
            oss << "br i1 " << (Operands[0] ? Operands[0]->getRefStr() : "null")
                << ", label " << (Operands[1] ? Operands[1]->getRefStr() : "null")
                << ", label " << (Operands[2] ? Operands[2]->getRefStr() : "null");
        } else if (OpcodeName == "phi" && !PhiIncoming.empty() && VTy) {
            oss << "phi " << VTy->str();
            for (size_t i = 0; i < PhiIncoming.size(); ++i) {
                oss << (i == 0 ? " " : ", ") << "[ "
                    << (PhiIncoming[i].second ? PhiIncoming[i].second->getRefStr() : "null")
                    << ", " << (PhiIncoming[i].first ? PhiIncoming[i].first->getRefStr() : "null")
                    << " ]";
            }
        } else if ((OpcodeName == "bitcast" || OpcodeName == "trunc" ||
                    OpcodeName == "zext" || OpcodeName == "sext" ||
                    OpcodeName == "sitofp" || OpcodeName == "uitofp" ||
                    OpcodeName == "fptosi" || OpcodeName == "fptoui" ||
                    OpcodeName == "fptrunc" || OpcodeName == "fpext" ||
                    OpcodeName == "inttoptr" || OpcodeName == "ptrtoint") &&
                   Operands.size() == 1 && Operands[0] && Operands[0]->getType() && VTy) {
            oss << OpcodeName << " " << Operands[0]->getType()->str() << " " << Operands[0]->getRefStr()
                << " to " << VTy->str();
        } else if (OpcodeName == "getelementptr" && Operands.size() >= 2 &&
                   Operands[0] && Operands[0]->getType() && Operands[1] && Operands[1]->getType()) {
            if (CmpPredicate == "inbounds_rodata") {
                oss << "getelementptr inbounds i8, i8 addrspace(2)* getelementptr inbounds ([64 x i8], [64 x i8] addrspace(2)* @cnst_alloca_1, i32 0, i32 0), "
                    << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr();
            } else if (CmpPredicate == "inbounds_rodata_ic") {
                oss << "getelementptr inbounds [64 x i8], [64 x i8] addrspace(2)* @cnst_alloca_1, i64 0, "
                    << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr();
            } else if (CmpPredicate == "inbounds_wg") {
                oss << "getelementptr inbounds i8, i8 addrspace(3)* getelementptr inbounds ([128 x i8], [128 x i8] addrspace(3)* @_wg_shared, i32 0, i32 0), "
                    << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr();
            } else if (CmpPredicate == "inbounds_wg_ic") {
                oss << "getelementptr inbounds [128 x i8], [128 x i8] addrspace(3)* @_wg_shared, i64 0, "
                    << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr();
            } else {
                oss << "getelementptr i8, " << Operands[0]->getType()->str() << " " << Operands[0]->getRefStr()
                    << ", " << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr();
            }
        } else if (OpcodeName == "load" && Operands.size() >= 1 && Operands[0] && Operands[0]->getType() && VTy) {
            oss << "load " << VTy->str() << ", " << Operands[0]->getType()->str() << " "
                << Operands[0]->getRefStr() << ", align 4";
        } else if (OpcodeName == "store" && Operands.size() >= 2 &&
                   Operands[0] && Operands[0]->getType() && Operands[1] && Operands[1]->getType()) {
            oss << "store " << Operands[0]->getType()->str() << " " << Operands[0]->getRefStr()
                << ", " << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr() << ", align 4";
        } else if (OpcodeName == "atomicrmw" && Operands.size() >= 2 &&
                   Operands[0] && Operands[0]->getType() && Operands[1] && Operands[1]->getType()) {
            oss << "atomicrmw " << (CmpPredicate.empty() ? "add" : CmpPredicate) << " "
                << Operands[0]->getType()->str() << " " << Operands[0]->getRefStr() << ", "
                << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr() << " seq_cst, align 4";
        } else if (OpcodeName == "cmpxchg" && Operands.size() >= 3 &&
                   Operands[0] && Operands[0]->getType() && Operands[1] && Operands[1]->getType() &&
                   Operands[2] && Operands[2]->getType()) {
            oss << "cmpxchg " << Operands[0]->getType()->str() << " " << Operands[0]->getRefStr() << ", "
                << Operands[1]->getType()->str() << " " << Operands[1]->getRefStr() << ", "
                << Operands[2]->getType()->str() << " " << Operands[2]->getRefStr() << " seq_cst seq_cst, align 4";
        } else if (OpcodeName == "extractvalue" && Operands.size() >= 2 && Operands[0]) {
            oss << "extractvalue { i32, i1 } " << Operands[0]->getRefStr() << ", " << Operands[1]->ConstInt;
        } else {
            oss << OpcodeName;
            if (FastMathNSZ) oss << " nsz";
            if (FastMathContract) oss << " contract";
            if (FastMathMaliNNan) oss << " malinnan";
            else if (FastMathNNan) oss << " nnan";
            if (NoUnsignedWrap) oss << " nuw";
            if (NoSignedWrap) oss << " nsw";
            if (IsExact) oss << " exact";
            if (!CmpPredicate.empty()) oss << " " << CmpPredicate;
            if (OpcodeName == "ret" && Operands.empty()) {
                oss << " void";
            } else if ((OpcodeName == "shufflevector" || OpcodeName == "extractelement" || OpcodeName == "select" || OpcodeName == "fcmp" || OpcodeName == "icmp") &&
                       !Operands.empty() && Operands[0] && Operands[0]->getType()) {
                oss << " " << Operands[0]->getType()->str();
            } else if (VTy && !VTy->isVoidTy()) {
                oss << " " << VTy->str();
            }
            if (!IntrinsicName.empty()) oss << " @" << IntrinsicName;
            for (size_t i = 0; i < Operands.size(); ++i) {
                oss << (i == 0 ? " " : ", ");
                if (Operands[i]) oss << Operands[i]->getRefStr();
                else oss << "null";
            }
        }
        if (!ShuffleMask.empty()) {
            bool AllZero = true;
            for (int m : ShuffleMask) {
                if (m != 0) { AllZero = false; break; }
            }
            oss << ", <" << ShuffleMask.size() << " x i32> ";
            if (AllZero) {
                oss << "zeroinitializer";
            } else {
                oss << "<";
                for (size_t i = 0; i < ShuffleMask.size(); ++i) {
                    if (i) oss << ", ";
                    oss << "i32 ";
                    if (ShuffleMask[i] < 0) oss << "undef";
                    else oss << ShuffleMask[i];
                }
                oss << ">";
            }
        }
        if (ByteOffset != 0) {
            oss << " [offset=" << ByteOffset << "]";
        }
        for (const auto& kv : getAllMetadata()) {
            oss << " !" << kv.first;
        }
        if (IncludeAttr) {
            oss << Attr.formatComment();
        }
        return oss.str();
    }


/// Global variable descriptor (e.g., WLS addrspace 3 or TLS addrspace 5).
class GlobalVariable : public Value {
public:
    unsigned AddressSpace = 0;
    uint32_t SizeInBytes = 0;
    uint32_t Alignment = 4;
    uint32_t AllocatedOffset = 0;

    GlobalVariable(std::string N, unsigned AS, uint32_t Sz, uint32_t Align = 4)
        : Value(std::move(N)), AddressSpace(AS), SizeInBytes(Sz), Alignment(Align) {}
};

/// Shader function containing Mali IR basic blocks, owned constants, and a Valhall MachineFunction.
class Function : public Value {
    Module* Parent = nullptr;
    bool Declaration = false;
    std::unique_ptr<MachineFunction> MF;
    uint32_t TmpCounter = 0;

public:
    std::vector<std::unique_ptr<BasicBlock>> Blocks;
    std::vector<std::unique_ptr<Value>> OwnedValues;
    std::string StageKind = "fragment";
    bool IsPilotShader = false;
    bool IsPositionShader = false;
    bool IsAttributeShader = false;
    bool ReferenceR55p0 = true;
    bool DenormFTZ32 = false;
    bool EmitBisect = false;
    PassDebugOptions* DebugOpts = nullptr;
    bool HasControlBarrier = false;
    bool HasSubgroupOps = false;
    uint32_t SpirvVersion = 0x00010500u;
    uint32_t SpirvByteSize = 0;
    uint32_t SpirvHash = 0;
    uint32_t OutputVertices = 0;
    uint32_t InputPrimMode = 0;

    Function(std::string N, Module* M, bool Decl = false);
    ~Function() override;

    Module* getParent() const { return Parent; }
    bool isDeclaration() const { return Declaration; }
    MachineFunction& getMachineFunction();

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

    std::string printIR(bool IncludeAttr = false) const {
        std::ostringstream oss;
        oss << "define void @" << Name << "() /* stage=" << StageKind << " */ {\n";
        for (size_t bbi = 0; bbi < Blocks.size(); ++bbi) {
            const auto& BB = Blocks[bbi];
            if (!(bbi == 0 && BB->getName().str() == "0")) {
                oss << BB->getName().str() << ":\n";
            }
            for (const auto& I : BB->InstList) {
                oss << "  " << I->print(IncludeAttr) << "\n";
            }
        }
        oss << "}\n";
        return oss.str();
    }
};

/// Compilation unit owning Mali IR functions, globals, and named metadata.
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
    PassDebugOptions* DebugOpts = nullptr;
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

} // namespace mali
