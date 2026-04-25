#include "db.cuh"
#include <stdexcept>

__global__ void BinaryKernel(const int *a, const int *b, int *out, int n, GpuOp op) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (op == GpuOp::Add) {
            out[idx] = a[idx] + b[idx];
        }
        else if (op == GpuOp::Sub) {
            out[idx] = a[idx] - b[idx];
        }
        else if (op == GpuOp::Mul) {
            out[idx] = a[idx] * b[idx];
        }
        else if (op == GpuOp::Div) {
            out[idx] = a[idx] / b[idx];
        }
    }
}

ComputeNode::ComputeNode(OpType op, int lhs, int rhs) : op(op), lhs(lhs), rhs(rhs) {}

ComputeNode::ComputeNode(OpType op, int lhs, int rhs, std::string table, std::string column) : op(op), lhs(lhs), rhs(rhs), table(std::move(table)), column(std::move(column)) {}

ColumnRef::ColumnRef(std::string table, std::string column) : table(std::move(table)), column(std::move(column)) {}

BinaryExpr::BinaryExpr(char op, std::shared_ptr<AstNode> lhs, std::shared_ptr<AstNode> rhs) : op(op), lhs(std::move(lhs)), rhs(std::move(rhs)) {}

Lexer::Lexer(const std::string &source) : src_(source) {}

void Lexer::SkipWhitespace() {
    while (pos_ < src_.size() && isspace(src_[pos_])) {
        ++pos_;
    }
}

Token Lexer::ParseIdentifier() {
    size_t start = pos_;
    while (pos_ < src_.size() && (isalnum(src_[pos_]) || src_[pos_] == '_')) {
        ++pos_;
    }
    return {TokenType::Identifier, src_.substr(start, pos_ - start)};
}

Token Lexer::Next() {
    SkipWhitespace();
    if (pos_ >= src_.size()) {
        return {TokenType::End, ""};
    }

    char c = src_[pos_];
    if (isalpha(c)) {
        return ParseIdentifier();
    }

    ++pos_;
    switch (c) {
        case '.': return {TokenType::Dot, "."};
        case '+': return {TokenType::Plus, "+"};
        case '-': return {TokenType::Minus, "-"};
        case '*': return {TokenType::Mul, "*"};
        case '/': return {TokenType::Div, "/"};
        case '(': return {TokenType::LParen, "("};
        case ')': return {TokenType::RParen, ")"};
        default: throw std::runtime_error("Unknown token");
    }
}

Parser::Parser(Lexer &lexer) : lexer_(lexer) {
    current_ = lexer_.Next();
}

void Parser::Advance() {
    current_ = lexer_.Next();
}

void Parser::Expect(TokenType type) {
    if (current_.type != type) {
        throw std::runtime_error("Unexpected token");
    }
    Advance();
}

std::shared_ptr<AstNode> Parser::Parse() {
    return ParseExpression();
}

std::shared_ptr<AstNode> Parser::ParseExpression() {
    auto node = ParseTerm();
    while (current_.type == TokenType::Plus || current_.type == TokenType::Minus) {
        char op = current_.text[0];
        Advance();
        node = std::make_shared<BinaryExpr>(op, node, ParseTerm());
    }
    return node;
}

std::shared_ptr<AstNode> Parser::ParseTerm() {
    auto node = ParseFactor();
    while (current_.type == TokenType::Mul || current_.type == TokenType::Div) {
        char op = current_.text[0];
        Advance();
        node = std::make_shared<BinaryExpr>(op, node, ParseFactor());
    }
    return node;
}

std::shared_ptr<AstNode> Parser::ParseFactor() {
    if (current_.type == TokenType::LParen) {
        Advance();
        auto node = ParseExpression();
        Expect(TokenType::RParen);
        return node;
    } else {
        std::string table = current_.text;
        Expect(TokenType::Identifier);
        Expect(TokenType::Dot);
        std::string column = current_.text;
        Expect(TokenType::Identifier);
        return std::make_shared<ColumnRef>(table, column);
    }
}


Database::~Database() {
    ClearGraph();
    for (auto& pair : deviceColumns_) {
        for (int* ptr : pair.second) {
            cudaFree(ptr);
        }
    }
}

void Database::AddTable(const std::string &table, const std::vector<std::string> &columns, const std::vector<std::vector<int>> &data) {
    schema_[table] = columns;
    hostData_[table] = data;
    size_t num_rows = data[0].size();
    tableSizes_[table] = num_rows;
    std::vector<int*> d_cols;
    for (const auto& colData : data) {
        int* d_ptr;
        cudaMalloc(&d_ptr, num_rows * sizeof(int));
        cudaMemcpy(d_ptr, colData.data(), num_rows * sizeof(int), cudaMemcpyHostToDevice);
        d_cols.push_back(d_ptr);
    }
    deviceColumns_[table] = d_cols;
}

int Database::BuildDag(AstNode* node) {
    if (auto* col = dynamic_cast<ColumnRef*>(node)) {
        nodes_.emplace_back(OpType::Load, -1, -1, col->table, col->column);
        return static_cast<int>(nodes_.size()) - 1;
    } 
    auto* expr = dynamic_cast<BinaryExpr*>(node);
    int lhs = BuildDag(expr->lhs.get());
    int rhs = BuildDag(expr->rhs.get());
    OpType op;
    if (expr->op == '+') {
        op = OpType::Add;
    }
    else if (expr->op == '-') {
        op = OpType::Sub;
    }
    else if (expr->op == '*') {
        op = OpType::Mul;
    }
    else {
        op = OpType::Div;
    }
    nodes_.emplace_back(op, lhs, rhs);
    return static_cast<int>(nodes_.size()) - 1;
}

void Database::ClearGraph() {
    if (graphExec_) {
        cudaGraphExecDestroy(graphExec_);
    }
    if (graph_) {
        cudaGraphDestroy(graph_);
    }
    for (int* ptr : tempBuffers_) {
        cudaFree(ptr);
    }
    tempBuffers_.clear();
    graph_ = nullptr;
    graphExec_ = nullptr;
    lastQuery_ = "";
}

std::vector<int> Database::Execute(const std::string &query) {
    if (query == lastQuery_ && graphExec_ != nullptr) {
        cudaGraphLaunch(graphExec_, 0);
        cudaStreamSynchronize(0);
        std::vector<int> result(lastNumRows_);
        cudaMemcpy(result.data(), nodeOutputs_[lastRootIdx_], lastNumRows_ * sizeof(int), cudaMemcpyDeviceToHost);
        return result;
    }
    ClearGraph();
    lastQuery_ = query;
    Lexer lexer(query);
    Parser parser(lexer);
    auto root = parser.Parse();
    nodes_.clear();
    lastRootIdx_ = BuildDag(root.get());
    size_t num_rows = 0;
    for (const auto& n : nodes_) {
        if (n.op == OpType::Load) {
            num_rows = tableSizes_[n.table];
            break;
        }
    }
    lastNumRows_ = num_rows;
    cudaGraphCreate(&graph_, 0);
    std::vector<cudaGraphNode_t> graphNodes(nodes_.size());
    nodeOutputs_.assign(nodes_.size(), nullptr);
    kernelParamsStore_.assign(nodes_.size(), {});
    n_vals_.assign(nodes_.size(), static_cast<int>(num_rows));
    op_vals_.assign(nodes_.size(), GpuOp::Add);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].op == OpType::Load) {
            const auto& cols = schema_[nodes_[i].table];
            int col_index = -1;
            for (size_t j = 0; j < cols.size(); ++j) {
                if (cols[j] == nodes_[i].column) {
                    col_index = static_cast<int>(j);
                    break;
                }
            }
            nodeOutputs_[i] = deviceColumns_[nodes_[i].table][col_index];
            cudaGraphAddEmptyNode(&graphNodes[i], graph_, nullptr, 0);
        } else {
            int* d_out;
            cudaMalloc(&d_out, num_rows * sizeof(int));
            tempBuffers_.push_back(d_out);
            nodeOutputs_[i] = d_out;

            if (nodes_[i].op == OpType::Add) {
                op_vals_[i] = GpuOp::Add;
            }
            else if (nodes_[i].op == OpType::Sub) {
                op_vals_[i] = GpuOp::Sub;
            }
            else if (nodes_[i].op == OpType::Mul) {
                op_vals_[i] = GpuOp::Mul;
            }
            else {
                op_vals_[i] = GpuOp::Div;
            }
            kernelParamsStore_[i] = { 
                &nodeOutputs_[nodes_[i].lhs], 
                &nodeOutputs_[nodes_[i].rhs], 
                &nodeOutputs_[i], 
                &n_vals_[i], 
                &op_vals_[i] 
            };
            cudaKernelNodeParams params = {};
            params.func = (void*)BinaryKernel;
            params.gridDim = dim3((static_cast<unsigned int>(num_rows) + 255) / 256);
            params.blockDim = dim3(256);
            params.kernelParams = kernelParamsStore_[i].data();
            std::vector<cudaGraphNode_t> deps = {graphNodes[nodes_[i].lhs], graphNodes[nodes_[i].rhs]};
            cudaGraphAddKernelNode(&graphNodes[i], graph_, deps.data(), deps.size(), &params);
        }
    }
    cudaGraphInstantiate(&graphExec_, graph_, nullptr, nullptr, 0);
    cudaGraphLaunch(graphExec_, 0);
    cudaStreamSynchronize(0);
    std::vector<int> result(num_rows);
    cudaMemcpy(result.data(), nodeOutputs_[lastRootIdx_], num_rows * sizeof(int), cudaMemcpyDeviceToHost);
    return result;
}