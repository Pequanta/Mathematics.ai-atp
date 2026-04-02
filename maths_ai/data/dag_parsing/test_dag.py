print("Starting test...")
from dag_handle import DAG_Representation, tokenize, parse_expr, parse_line
print("Imported.")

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

for i, line in enumerate(state.split('\n')):
    print(i, line)
    toks = tokenize(line)
    print("Toks:", toks)
    parsed = parse_line(line)
    print("Parsed!")

print("All lines parsed.")
dag = DAG_Representation()
nodes, edges = dag.build_dag_proofs_to_goals(state)
print("Parsed nodes:", len(nodes))
print("Parsed edges:", len(edges))
