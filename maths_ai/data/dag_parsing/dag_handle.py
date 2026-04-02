import re

class ASTNode:
    def __init__(self, type_name, value=None, children=None):
        self.type_name = type_name
        self.value = value
        self.children = children or []
        self._hash = None

    def __repr__(self):
        if self.children:
            return f"({self.type_name} {self.value + ' ' if self.value else ''}" + " ".join(map(repr, self.children)) + ")"
        return f"{self.type_name}({self.value})"

    def compute_hash(self):
        if self._hash is None:
            child_hashes = tuple(c.compute_hash() for c in self.children)
            self._hash = hash((self.type_name, self.value, child_hashes))
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, ASTNode): return False
        return self.compute_hash() == other.compute_hash()

    def __hash__(self):
        return self.compute_hash()

def tokenize(text):
    # Match symbols, parentheses, brackets
    token_pattern = r'\(|\)|\{|\}|\[|\]|\u22a2|:|=|->|\u2192|,|[^\s\(\)\{\}\[\]:=,\u22a2\u2192]+'
    return re.findall(token_pattern, text)

def parse_expr(tokens, index=0):
    if index >= len(tokens):
        return None, index
    
    token = tokens[index]
    
    if token in ['(', '{', '[']:
        closing = { '(': ')', '{': '}', '[': ']' }[token]
        children = []
        index += 1
        while index < len(tokens) and tokens[index] != closing:
            node, index = parse_expr(tokens, index)
            if node:
                children.append(node)
        # Skip the closing bracket
        if index < len(tokens):
             index += 1
        return ASTNode("Group", token, children), index
    
    return ASTNode("Symbol", token), index + 1

def parse_line(line):
    tokens = tokenize(line)
    nodes = []
    idx = 0
    while idx < len(tokens):
        node, idx = parse_expr(tokens, idx)
        if node:
            nodes.append(node)
            
    for i, n in enumerate(nodes):
        if n.type_name == "Symbol" and n.value == ":":
            return ASTNode("Typing", None, [
                ASTNode("App", None, nodes[:i]), 
                ASTNode("App", None, nodes[i+1:])
            ])
            
    return ASTNode("App", None, nodes)

class DAG_Representation:
    def __init__(self):
        self.nodes = {}  # hash -> ASTNode
        self.edges = []  # (parent_hash, child_hash)
        
    def _add_node_recursive(self, node):
        h = node.compute_hash()
        if h not in self.nodes:
            self.nodes[h] = node
        for c in node.children:
            ch = self._add_node_recursive(c)
            self.edges.append((h, ch))
        return h

    def construct_dag(self, state_str):
        # Default construction for legacy compatibility, builds both depending on usage
        return self.build_dag_proofs_to_goals(state_str)

    def parse_state(self, state_str):
        lines = state_str.strip().split('\n')
        hypotheses = []
        goal = None
        for line in lines:
            line = line.strip()
            if not line: continue
            if line.startswith('\u22a2') or line.startswith('|-'):
                goal_str = line[1:].strip()
                goal = parse_line(goal_str)
            else:
                hypotheses.append(parse_line(line))
        return hypotheses, goal

    def canonicalize(self, ast_nodes):
        # We replace variables declared in Typing nodes with canonical names
        # e.g. Left : Right -> Left is a variable.
        var_map = {}
        var_counter = 0

        def _scan_for_vars(node):
            nonlocal var_counter
            if node.type_name == "Typing":
                left = node.children[0]
                if left.type_name == "App" and len(left.children) == 1:
                    sym = left.children[0]
                    if sym.type_name == "Symbol" and sym.value not in var_map:
                        var_map[sym.value] = f"VAR_{var_counter}"
                        var_counter += 1
            for c in node.children:
                _scan_for_vars(c)

        for n in ast_nodes:
            if n: _scan_for_vars(n)

        def _apply_canonicalization(node):
            if node.type_name == "Symbol" and node.value in var_map:
                new_node = ASTNode("Symbol", var_map[node.value])
                return new_node
            new_children = [_apply_canonicalization(c) for c in node.children]
            return ASTNode(node.type_name, node.value, new_children)

        return [_apply_canonicalization(n) if n else None for n in ast_nodes]

    def build_dag_proofs_to_goals(self, state_str):
        hypotheses, goal = self.parse_state(state_str)
        nodes = self.canonicalize(hypotheses + [goal])
        
        self.nodes = {}
        self.edges = []
        
        root = ASTNode("State", None, nodes)
        self._add_node_recursive(root)
        
        return self.nodes, self.edges

    def build_dag_goals_to_proofs(self, state_str):
        # Same structure, but we might want to direct edges differently or focus on goals
        # Here we inverse the edges to represent goal-to-proof dependencies
        hypotheses, goal = self.parse_state(state_str)
        nodes = self.canonicalize([goal] + hypotheses)
        
        self.nodes = {}
        self.edges = []
        
        root = ASTNode("State", None, nodes)
        self._add_node_recursive(root)
        
        # Invert edges
        self.edges = [(c, p) for (p, c) in self.edges]
        
        return self.nodes, self.edges

if __name__ == "__main__":
    state = """C : Type u\u2081
inst\u271d\u00b2 : Category.{v\u2081, u\u2081} C
D : Type u\u2082
inst\u271d\u00b9 : Category.{v\u2082, u\u2082} D
E : Type u\u2083
inst\u271d : Category.{v\u2083, u\u2083} E
e : C \u224c D
F : D \u2964 E
X : D
\u22a2 (e.invFunIdAssoc F).hom.app X = F.map (e.counit.app X)"""

    dag = DAG_Representation()
    nodes, edges = dag.build_dag_proofs_to_goals(state)
    print("Parsed nodes:", len(nodes))
    print("Parsed edges:", len(edges))
