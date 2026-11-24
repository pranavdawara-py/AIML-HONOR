def output_decorator(title):
    def decorator(func):
        def wrapper(*args, **kwargs):
            print("=" * 30)
            print("Operation:", title)
            print("Input:", args)
            result = func(*args, **kwargs)
            print("Output:", result)
            print("=" * 30)
            return result
        return wrapper
    return decorator

@output_decorator("Addition")
def add(a, b):
    return a + b
@output_decorator("Multiplication")
def multiply(a, b):
    return a * b

add(15, 25)
add(100, 45)
multiply(6, 8)