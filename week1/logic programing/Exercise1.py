from kanren import run, var, eq

x = var()
y = var()

results = run(1, x, eq(y, 5), eq(x, y))

print("Value of x:", results)