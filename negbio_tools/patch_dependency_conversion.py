# patch_dependency_conversion.py: restores the universal-dependency conversion that NegBio's negation rules need.
#
# NegBio's negation and uncertainty patterns are written for universal dependencies (labels such as nmod:of and conj:or).
# The helper package StanfordDependencies checks if the CoreNLP converter supports them by catching the error type
# that older versions of JPype1 raised. Newer JPype1 versions raise a different error, so the helper wrongly concludes the
# support is missing, prints "This jar doesn't support universal dependencies, falling back to Stanford Dependencies",
# and many negation rules, especially those for lists, never match. This patch changes that check in the installed helper.
#
# Usage, once, inside the NegBio Python environment:
#     python negbio_tools/patch_dependency_conversion.py
# It refuses to change a file it does not recognize.
# After the patch, the warning above no longer appears when NegBio runs.
import pathlib
import StanfordDependencies

p = pathlib.Path(StanfordDependencies.__file__).parent / "JPypeBackend.py"
s = p.read_text()
old = """        except TypeError:
            # this is JPype's way of saying that it doesn't exist so we
            # fall back to the original converter
            self.universal_converter = self.converter
"""
new = """        except TypeError as te:
            if "No matching overloads" not in str(te):
                self.universal_converter = self.converter
"""
if new in s:
    print("already patched, nothing to do:", p)
else:
    assert s.count(old) == 1, "pattern not found exactly once: the installed helper differs from the expected version"
    p.write_text(s.replace(old, new))
    print("patched", p)
