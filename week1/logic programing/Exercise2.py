from kanren import run, var, membero

x = var()

results = run(0, x, membero(x, (1, 2, 3)))

print("Members:", results)
