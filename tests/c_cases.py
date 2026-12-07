"""Self-contained C functions with harnesses for differential (compile-and-run) testing of the operators."""
CASES = {}

CASES["basic"] = (r'''
int f(int a, char *b)
{
  int c = a, d;
  char buf[16];
  d = 0;
  if (c > 3) c++; else d++;
  while (d < 5) { d += 2; }
  strcpy(buf, "hi\n%s");
  printf(buf, b);
  return c + d;
}
''', r'''int main(void){ printf("%d\n", f(2,"x")); printf("%d\n", f(9,"yy")); return 0; }''')

CASES["loops_switch"] = (r'''
int g(int n)
{
  int i, j, acc = 0;
  for (i = 0; i < n; i++) {
    for (j = 0; j < i; j++) {
      switch ((i + j) % 4) {
        case 0: acc += 1; break;
        case 1: acc += 2;
        case 2: acc += 3; break;
        default: acc -= 1;
      }
      if (acc > 50) goto done;
    }
  }
done:
  return acc;
}
''', r'''int main(void){ for (int k=0;k<12;k++) printf("%d\n", g(k)); return 0; }''')

CASES["do_while_else"] = (r'''
int h(int x)
{
  int r = 0;
  do {
    if (x & 1) r += x; else if (x > 10) r -= 1; else r += 2;
    x--;
  } while (x > 0);
  if (r > 20) r = 20;
  else r = r * 2;
  return r;
}
''', r'''int main(void){ for (int k=0;k<25;k+=3) printf("%d\n", h(k)); return 0; }''')

CASES["members_and_macro"] = (r'''
struct item { int len; int val; };
int k(struct item *it, int len)
{
#define BUMP(x) do { (x) += len; } while (0)
  int total = 0;
  int val = it->val;
  BUMP(total);
  total += it->len + val + len;
  return total;
}
''', r'''int main(void){ struct item a = {3, 4}; printf("%d\n", k(&a, 5)); struct item b = {10, -2}; printf("%d\n", k(&b, 1)); return 0; }''')

CASES["strings_escapes"] = (r'''
int s(const char *in)
{
  const char *msg = "tab\there \"q\" \\ \x41\101 end\n";
  int n = 0;
  while (*msg) { n += *msg; msg++; }
  printf("%s|%s\n", "a\x31" "b", in);
  return n + (int)sizeof("abc");
}
''', r'''int main(void){ printf("%d\n", s("zz")); return 0; }''')

CASES["static_ptr_cond"] = (r'''
int p(int *arr, int n)
{
  static int calls = 0;
  int *q = arr, *end = arr + n;
  int best = -1000;
  calls++;
  while (q < end) {
    best = (*q > best) ? *q : best;
    q++;
  }
  return best * 10 + calls;
}
''', r'''int main(void){ int a[5]={3,9,2,7,1}; printf("%d\n", p(a,5)); printf("%d\n", p(a,3)); return 0; }''')

CASES["recursion_fnptr"] = (r'''
int fib(int n)
{
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}
''', r'''int main(void){ for (int k=0;k<15;k++) printf("%d\n", fib(k)); return 0; }''')

CASES["void_fn"] = (r'''
void v(int *out, int n)
{
  int i;
  for (i = 0; i < n; i++) { out[i] = i * i; if (i == 3) return; }
  out[0] = 99;
}
''', r'''int main(void){ int a[8]={0}; v(a,8); for(int i=0;i<8;i++) printf("%d\n", a[i]); int b[8]={0}; v(b,2); for(int i=0;i<3;i++) printf("%d\n", b[i]); return 0; }''')

CASES["pointer_decl_forms"] = (r'''
long q(const unsigned char *data, unsigned long size)
{
  unsigned long i;
  long sum = 0, prod = 1;
  unsigned char *copy = (unsigned char *)malloc(size);
  if (!copy) return -1;
  for (i = 0; i < size; i++) copy[i] = data[i] ^ 0x5a;
  for (i = 0; i < size; i++) { sum += copy[i]; prod = (prod * (copy[i] % 7 + 1)) % 1000003; }
  free(copy);
  return sum + prod;
}
''', r'''int main(void){ unsigned char d[6]={1,2,3,4,5,6}; printf("%ld\n", q(d,6)); printf("%ld\n", q(d,2)); return 0; }''')

CASES["init_and_localstruct"] = (r'''
int w(int x, int y)
{
  struct pt { int x; int y; } origin = { 0, 0 };
  int vals[3] = { x, y, x + y };
  struct pt p2;
  int t = 0;
  p2.x = vals[0]; p2.y = vals[1];
  for (int i = 0; i < 3; i++) t += vals[i] * (i + 1);
  return t + p2.x - origin.y;
}
''', r'''int main(void){ printf("%d\n", w(3,4)); printf("%d\n", w(-1,7)); return 0; }''')

CASES["goto_cleanup"] = (r'''
int z(int n)
{
  int rc = -1;
  char *buf = (char *)malloc(n > 0 ? n : 1);
  if (!buf) goto out;
  if (n > 4) { rc = 1; goto free_buf; }
  rc = 0;
free_buf:
  free(buf);
out:
  return rc;
}
''', r'''int main(void){ printf("%d %d %d\n", z(2), z(9), z(0)); return 0; }''')

HEADER = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
