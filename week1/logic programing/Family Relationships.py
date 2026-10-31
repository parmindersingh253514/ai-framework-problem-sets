from kanren import Relation, facts, run, var, lall

# 1. Define the parent relation
parent = Relation()

# 2. Add base facts: parent(parent_name, child_name)
facts(parent,
    ("Abe", "Homer"),
    ("Homer", "Bart"),
    ("Homer", "Lisa"),
    ("Homer", "Maggie"),
    ("Mona", "Homer")
)

# 3. Define the grandparent relational function
def grandparent(x, z):
    p = var()
    return lall(parent(x, p), parent(p, z))

# 4. Test Queries
g = var()

# Query 1: Who are the grandparents of Bart?
grandparents_of_bart = run(0, g, grandparent(g, "Bart"))
print("Grandparents of Bart:", grandparents_of_bart)

# Query 2: Who are the grandchildren of Abe?
gc = var()
grandchildren_of_abe = run(0, gc, grandparent("Abe", gc))
print("Grandchildren of Abe:", grandchildren_of_abe)