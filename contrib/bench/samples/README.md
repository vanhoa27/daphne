# directory for generated files

to generate daphne scripts for testing: `for i in {1..12}; do; python3 contrib/bench/collect.py render-template --out contrib/bench/samples/syrkFloat-$i.daph --template single.j2 --template single.j2 --func syrk::syrkFloat; done`
