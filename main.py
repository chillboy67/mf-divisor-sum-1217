"""Divisor-sum sprint: sigma(X) for up to 128 integers below 2^62.

Strategy: strip small factors by trial division, prove primality with the
deterministic seven-base Miller-Rabin set for 64-bit integers, and split
what is left with Brent's variant of Pollard's rho (batched gcd, so the
inner loop is mostly modular multiplications). Sigma is then the usual
multiplicative product over prime powers. Results are cached, so repeated
inputs are free. Everything is deterministic: rho's polynomials are seeded
from the number being factored, never from the clock or OS randomness.
"""

import os
import sys
from math import gcd, isqrt


def small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(limit + 1) if sieve[i]]


PRIMES = small_primes()
# Deterministic Miller-Rabin bases for n < 2^64.
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Deterministic pseudo-random stream seeded by n (xorshift64).
    state = (n ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF or 0x2545F4914F6CDD1D

    def rnd():
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        return state

    while True:
        y = rnd() % n
        c = rnd() % (n - 1) + 1
        m = 128
        g = r = q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        # Degenerate polynomial for this n; draw another and retry.


def factor_into(n, out):
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    root = isqrt(n)
    if root * root == n:
        factor_into(root, out)
        factor_into(root, out)
        return
    d = pollard_brent(n)
    factor_into(d, out)
    factor_into(n // d, out)


def sigma(x):
    n = x
    factors = []
    for p in PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            factors.append(p)
            n //= p
        if n == 1:
            break
    if n > 1:
        factor_into(n, factors)
    factors.sort()
    result = 1
    i = 0
    while i < len(factors):
        p = factors[i]
        term = 1
        power = 1
        while i < len(factors) and factors[i] == p:
            power *= p
            term += power
            i += 1
        result *= term
    return result


def solve_bytes(raw):
    data = raw.split()
    if not data:
        return b""
    count = int(data[0])
    cache = {}
    lines = []
    for token in data[1:1 + count]:
        x = int(token)
        value = cache.get(x)
        if value is None:
            value = sigma(x)
            cache[x] = value
        lines.append(str(value))
    return ("\n".join(lines) + "\n").encode() if lines else b""


def main():
    # The harness hands one case as /input/<id>.in -> /output/<id>.out
    # (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR under the process driver);
    # with no input file present, fall back to stdin -> stdout.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = [n for n in sorted(os.listdir(in_dir)) if n.endswith(".in")]
    if not names:
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()))
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            raw = fh.read()
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(solve_bytes(raw))


if __name__ == "__main__":
    main()
