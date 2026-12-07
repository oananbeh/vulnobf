"""Synthetic PrimeVul-format fixtures for offline smoke tests. Not real data: never used for reported results."""
import json, os, random

HERE = os.path.dirname(__file__)

VULN = '''int copy_{n}(char *dst, const char *src, int count)
{{
  char tmp[{sz}];
  int i;
  /* {note} */
  strcpy(tmp, src);
  for (i = 0; i < count; i++) {{
    dst[i] = tmp[i];
  }}
  if (count > {sz}) {{
    printf("large copy %d\\n", count);
  }}
  return count;
}}
'''
PATCH = '''int copy_{n}(char *dst, const char *src, int count)
{{
  char tmp[{sz}];
  int i;
  /* {note} */
  if (strlen(src) >= sizeof(tmp) || count > {sz}) {{
    return -1;
  }}
  strncpy(tmp, src, sizeof(tmp) - 1);
  tmp[sizeof(tmp) - 1] = 0;
  for (i = 0; i < count; i++) {{
    dst[i] = tmp[i];
  }}
  return count;
}}
'''


def build(split, n_pairs, seed):
    rng = random.Random(seed)
    rows = []
    for p in range(n_pairs):
        n = rng.randint(1, 10 ** 6)
        sz = rng.choice([16, 32, 64, 128])
        note = rng.choice(["copy input", "buffer", "legacy path", "fast path"])
        commit = f"{split}{p:04d}{seed:02d}"
        for target, tpl in ((1, VULN), (0, PATCH)):
            rows.append({"idx": len(rows), "project": "synthetic", "commit_id": commit, "target": target,
                         "func": tpl.format(n=n, sz=sz, note=note), "cwe": ["CWE-120"], "cve": "NONE"})
    return rows


def main(out_dir=os.path.join(HERE, "fixtures")):
    os.makedirs(out_dir, exist_ok=True)
    for split, n, seed in (("train", 40, 1), ("valid", 10, 2), ("test", 20, 3)):
        with open(os.path.join(out_dir, f"primevul_{split}_paired.jsonl"), "w") as f:
            for r in build(split, n, seed):
                f.write(json.dumps(r) + "\n")
    return out_dir


if __name__ == "__main__":
    print(main())
