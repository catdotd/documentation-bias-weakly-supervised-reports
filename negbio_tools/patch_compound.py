import os, sys, shutil
path = os.path.expanduser("~/NegBio/negbio/chexpert/stages/classify.py")
src = open(path).read()
if "COMPOUND_INHERITANCE" in src:
    print("already patched, nothing to do")
    sys.exit(0)
old = """            for loc in locs:
                for node in neg_detector.find_nodes(g, loc[0], loc[1]):
                    # Match pre-negation uncertainty rules first.
                    preneg_m = self.match_prenegation_uncertainty(g, node)
                    if preneg_m:
                        yield UNCERTAINTY, preneg_m, loc
                    else:
                        # Then match negation rules.
                        neg_m = self.match_neg(g, node)
                        if neg_m:
                            yield NEGATION, neg_m, loc
                        else:
                            # Finally match post-negation uncertainty rules.
                            postneg_m = self.match_uncertainty(g, node)
                            if postneg_m:
                                yield UNCERTAINTY, postneg_m, loc
"""
new = """            # COMPOUND_INHERITANCE (deviation from the original NegBio):
            # a mention word that only modifies a noun (a compound dependent,
            # such as "heart" in "heart silhouette") inherits the assertion of
            # the noun it modifies when the word itself matches no rule.
            for loc in locs:
                for node in neg_detector.find_nodes(g, loc[0], loc[1]):
                    result = self._classify_node(g, node)
                    seen = set([node])
                    current = node
                    while result is None:
                        heads = [u for u, _, d in g.in_edges(current, data=True)
                                 if d.get('dependency') == 'compound' and u not in seen]
                        if not heads:
                            break
                        current = heads[0]
                        seen.add(current)
                        result = self._classify_node(g, current)
                    if result is not None:
                        yield result[0], result[1], loc

    def _classify_node(self, g, node):
        \"\"\"Original per-node rule order. Returns (name, matcher) or None.\"\"\"
        # Match pre-negation uncertainty rules first.
        preneg_m = self.match_prenegation_uncertainty(g, node)
        if preneg_m:
            return UNCERTAINTY, preneg_m
        # Then match negation rules.
        neg_m = self.match_neg(g, node)
        if neg_m:
            return NEGATION, neg_m
        # Finally match post-negation uncertainty rules.
        postneg_m = self.match_uncertainty(g, node)
        if postneg_m:
            return UNCERTAINTY, postneg_m
        return None
"""
if old not in src:
    print("ERROR: the expected original code was not found; nothing changed")
    sys.exit(1)
shutil.copy(path, path + ".orig")
open(path, "w").write(src.replace(old, new))
print("patched; original saved as classify.py.orig")
