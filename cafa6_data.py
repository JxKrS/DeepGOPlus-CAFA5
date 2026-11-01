# Ensure prop_annotations is saved as a list, not a set
prop_annotations.append(list(annots_set))
for go_id in annots_set:
    cnt[go_id] += 1

df = pd.DataFrame({
    'index': range(len(proteins)),
    'proteins': proteins,
    'accessions': proteins,
    'sequences': sequences,
    'annotations': prop_annotations,
    'exp_annotations': prop_annotations,
    'prop_annotations': prop_annotations,  # Saved strictly as a list
    'interpros': [[] for _ in range(len(proteins))],
    'orgs': ['9606'] * len(proteins),
    'cafa_target': [True] * len(proteins)
})
