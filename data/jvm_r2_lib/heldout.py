"""Held-out engineering calculations with Python-generated expected values."""
from .spec import Task


def formulas(i):
    step = [2, 3, 4, 5, 7, 8, 12][i]
    yield ("pitchClass", f"Transpose MIDI note x up {step} semitones and return its pitch class (C=0).",
           f"(x + {step}) % 12", lambda x: (x+step) % 12)
    yield ("packedChannel", f"Extract the unsigned 3-bit field starting at bit {i} of x (LSB is bit 0).",
           f"(x / {2**i}) % 8", lambda x: (x >> i) & 7)
    yield ("grayField", f"Convert x to reflected Gray code (x XOR floor(x/2)). "
           f"Return its low {step} bits as an unsigned integer.",
           f"(x ^ (x / 2)) % {2**step}", lambda x: (x ^ (x >> 1)) & (2**step-1))
    yield ("gridColumn", f"Return the zero-based column of cell x in a snake traversal of width {step}, "
           "first row left to right. Cell numbers start at zero.",
           f"(x % {step}) + (x / {step} % 2) * ({step-1} - 2 * (x % {step}))",
           lambda x: step-1-x%step if x//step%2 else x%step)
    yield ("vatDue", f"Prices are in cents. Calculate {step}% tax on x, rounded to nearest cent, ties up.",
           f"(x * {step} + 50) / 100", lambda x: (x*step+50)//100)
    yield ("polygonEdges", f"Count shared edges when x regular {step+3}-gons form a closed mesh, "
           "each edge incident to two faces. Return floor of the theoretical count even for impossible meshes.",
           f"x * {step+3} / 2", lambda x: x*(step+3)//2)
    yield ("baseDigits", f"Return the sum of the two least significant base-{step} digits of x, zero padded.",
           f"x % {step} + x / {step} % {step}", lambda x: sum(divmod(x % (step**2), step)))
    yield ("weekOffset", f"Day zero is weekday {i} (Monday=0). How many days from day x until Monday, "
           "counting today as zero if Monday?",
           f"(7 - (x + {i}) % 7) % 7", lambda x: (-x-i)%7)
    if i < 6:
        yield ("filmFrames", f"At {step*6} frames per second how many full frames fit in x milliseconds?",
               f"x * {step*6} / 1000", lambda x: x*step*6//1000)
        yield ("thermalScale", f"A sensor has raw zero point {step} and {i+2} ticks per degree. "
               "Convert x to degrees rounded down toward negative infinity.",
               f"Math.floorDiv(x - {step}, {i+2})", lambda x: (x-step)//(i+2))


def tasks():
    for i in range(7):
        for name, prompt, expr, oracle in formulas(i):
            if i == 6 and name in {"baseDigits", "weekOffset", "polygonEdges", "vatDue"}:
                continue
            cases = [(x, oracle(x)) for x in (0, 1, 4, 7, 12, 25, 50, 113, 255, 1023, 9999)]
            prompt += " Assume 0 <= x <= 9999."
            yield Task(name, "java", i, f"Implement public static int Solution.{name}(int x). "+prompt,
                       f"public class Solution {{\n    public static int {name}(int x) {{\n"
                       f"        return {expr};\n    }}\n}}",
                       "\n".join(f"assert Solution.{name}({x}) == {y};" for x, y in cases))
            expr = expr.replace(" ^ ", " xor ")
            yield Task(name, "kotlin", i, f"Implement top-level fun {name}(x: Int): Int. "+prompt,
                       f"fun {name}(x: Int): Int = {expr}",
                       "\n".join(f"check({name}({x}) == {y})" for x, y in cases))
