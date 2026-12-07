from url_feature_extractor import TLD_EXTRACTOR

rules = sorted(TLD_EXTRACTOR.tlds)

with open("public_suffixes.txt", "w", encoding="utf-8") as file:
    for rule in rules:
        file.write(rule + "\n")

print("Public suffix rules exported successfully.")
print(f"Total rules: {len(rules)}")