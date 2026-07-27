"""Static audit of src/model.py for stationarity and leakage compliance."""
from pathlib import Path

src = Path("src/model.py").read_text(encoding="utf-8")
lines = src.splitlines()

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

# -----------------------------------------------------------------------
# CHECK 1: scaler.fit() must only appear ONCE and AFTER the split
# -----------------------------------------------------------------------
print("=" * 60)
print("CHECK 1: scaler.fit() call sites")
print("=" * 60)
fit_lines = [(i + 1, l) for i, l in enumerate(lines) if "scaler" in l.lower() or ".fit(" in l]
for lineno, l in fit_lines:
    print(f"  L{lineno:3d}: {l}")

# Count actual .fit( calls on scaler
actual_fit_calls = [(i + 1, l.strip()) for i, l in enumerate(lines)
                    if "self.scaler.fit(" in l or ("scaler" in l and ".fit(" in l and "transform" not in l)]
fit_transform_calls = [(i + 1, l.strip()) for i, l in enumerate(lines) if "fit_transform" in l]

print()
if fit_transform_calls:
    for lineno, l in fit_transform_calls:
        print(f"  {FAIL} fit_transform() found at L{lineno}: {l}")
else:
    print(f"  {PASS} No fit_transform() calls found.")

print()
if len(actual_fit_calls) == 1:
    lineno, l = actual_fit_calls[0]
    print(f"  {PASS} Exactly one .fit() call at L{lineno}: {l}")
else:
    print(f"  {FAIL} Expected 1 .fit() call, found {len(actual_fit_calls)}:")
    for lineno, l in actual_fit_calls:
        print(f"         L{lineno}: {l}")

# Verify .fit() is called on X_train, not on full X
fit_on_train = [l for _, l in actual_fit_calls if "X_train" in l]
print()
if fit_on_train:
    print(f"  {PASS} scaler.fit() argument contains 'X_train': {fit_on_train[0]}")
else:
    print(f"  {FAIL} scaler.fit() is NOT called on X_train.")

# -----------------------------------------------------------------------
# CHECK 2: No absolute price columns in feature matrix (_FEATURE_COLS)
# -----------------------------------------------------------------------
print()
print("=" * 60)
print("CHECK 2: Absolute price columns in _FEATURE_COLS")
print("=" * 60)

in_block = False
feature_col_entries = []
for line in lines:
    if "_FEATURE_COLS" in line and "=" in line:
        in_block = True
    if in_block:
        stripped = line.strip().strip('"').strip("'").strip(",").strip('"')
        feature_col_entries.append(stripped)
    if in_block and line.strip() == "]":
        break

forbidden = {"Open", "High", "Low", "Close", "Volume", "EMA_200", "ATR_14"}
violations = [e for e in feature_col_entries if e in forbidden]

print(f"  Feature columns defined in _FEATURE_COLS:")
for e in feature_col_entries:
    marker = f"  {FAIL} ABSOLUTE PRICE" if e in forbidden else "       OK"
    print(f"    {marker}: {e!r}")

print()
if violations:
    print(f"  {FAIL} Absolute price columns found in feature matrix: {violations}")
else:
    print(f"  {PASS} No absolute price columns in _FEATURE_COLS.")

# -----------------------------------------------------------------------
# CHECK 3: What does _build_ml_features() assign into feat[]?
# -----------------------------------------------------------------------
print()
print("=" * 60)
print("CHECK 3: Raw df[] column references inside _build_ml_features()")
print("=" * 60)

in_fn = False
raw_price_violations = []
for i, line in enumerate(lines):
    if "def _build_ml_features" in line:
        in_fn = True
    if in_fn and i > 0 and line.strip().startswith("def ") and "_build_ml_features" not in line:
        break
    if in_fn:
        for col in ["Open", "High", "Low", "Volume"]:
            # Close is allowed only inside formulas (not assigned directly to feat[])
            if f'self.df["{col}"]' in line or f"self.df['{col}']" in line:
                tag = "DIRECT CLOSE" if col == "Close" else "ABSOLUTE PRICE"
                raw_price_violations.append((i + 1, col, line.strip()))
                print(f"  L{i+1:3d}: {FAIL} {tag} used: {line.strip()}")

        if "self.df[" in line:
            print(f"  L{i+1:3d}:      {line.strip()}")

if not raw_price_violations:
    print()
    print(f"  {PASS} No raw absolute price columns directly assigned into feat[].")
else:
    print()
    print(f"  {FAIL} Raw price column violations: {[(r[1], r[0]) for r in raw_price_violations]}")

# -----------------------------------------------------------------------
# SUMMARY
# -----------------------------------------------------------------------
print()
print("=" * 60)
print("AUDIT SUMMARY")
print("=" * 60)
checks = [
    ("No fit_transform()", not fit_transform_calls),
    ("Exactly one scaler.fit() call", len(actual_fit_calls) == 1),
    ("scaler.fit() on X_train only", bool(fit_on_train)),
    ("No absolute prices in _FEATURE_COLS", not violations),
]
all_pass = all(r for _, r in checks)
for name, result in checks:
    status = PASS if result else FAIL
    print(f"  {status}  {name}")
print()
print(f"  Overall: {'ALL CHECKS PASSED' if all_pass else 'ONE OR MORE CHECKS FAILED'}")
