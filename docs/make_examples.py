"""Regenerate the example images of the README: python docs/make_examples.py"""
from pathlib import Path

from beadview import CGMapping

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs' / 'images'

EXAMPLES = {
	'octane': "{[#C1A][#C1B]}.{#C1A=CCCC[$],#C1B=[$]CCCC}",
	'benzene': "{[#TC5]1[#TC5][#TC5]1}.{#TC5=[$]cc[$]}",
	'phenol': "{[#TC5]1[#TC5][#TN6]1}.{#TC5=[$]cc[$],#TN6=[$]c(O)c[$]}",
}

AZOBENZENE = ("{[#TC5;n=R1]1.2[#TC5A;n=R2].3[#TC5;n=R3]1.([#U;n=U4]23)[#TN1a;n=N5]"
			  "[#TC5;n=R6]1.2[#TC5A;n=R8].3[#TC5;n=R7]1.([#U;n=U9]23)}."
			  "{#TC5=[!]ccc[!]/[>],#TC5A=[!]ccc[!],#TN1a=[<]nn[<]}")


def main():
	OUT.mkdir(parents=True, exist_ok=True)
	for name, cgs in EXAMPLES.items():
		CGMapping(cgs).save(OUT / f'{name}.svg', show_bead_labels=True, remove_background=False)

	azobenzene = CGMapping(AZOBENZENE)
	azobenzene.read_itp(ROOT / 'tests' / 'data' / 'azobenzene.itp')
	azobenzene.save(OUT / 'azobenzene.svg', show_bead_labels=True, show_bonds=True,
					show_vs_construction=True, remove_background=False)


if __name__ == '__main__':
	main()
