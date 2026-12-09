# LOOKALIKES examples

Ten photographs and 22 queries, each photograph containing two or more
visually similar categories. The pixels never change between queries; only
the layout does.

| photograph | queried as | expected |
|---|---|---|
| `pexels-gabby-k-7412103.jpg` | Almond / Pistachio | 54 / 61 |
| `13.jpg` | Gala / Granny Smith | 50 / 45 |
| `pexels-diego-pontes-901015-2323398_1.jpg` | Maki Roll / Nigiri | 18 / 6 |
| `pexels-nadin-sh-78971847-31688223.jpg` | Chicken Egg / Quail Egg | 5 / 12 |
| `3954999841_37fb00e81e_o.jpg` | Habanero / Jalapeno | 30 / 15 |
| `8.jpg` | Fusilli / Penne | 16 / 11 |
| `10895848985.jpg` | Female / Male Mallard | 16 / 8 |
| `10366380585_4822ea5038_o.jpg` | Cayenne / Habanero / Jalapeno / Poblano | 8 / 26 / 10 / 9 |
| `27512877571.jpg` | Baby Blue Eyes / California Poppy | 13 / 37 |
| `pexels-cristian-rojas-7947793.jpg` | Polished / Raw finish | 6 / 9 |

These are examples, not a benchmark. They were chosen because the counter
gets **every** category in the photograph close to its ground truth, so they
show what the method does when it works. The full numbers, including where
it does not, are in the paper.

The last two are worth a look. `10366380585` asks for four pepper varieties
in one bowl. `pexels-cristian-rojas` separates the same stone by surface
finish rather than by category, which is a distinction no class name carries.

## Layouts

One JSON per query, named `<photo>__<Category>.json`, in the format
`Layout.from_json` reads. They are the layouts the paper's upsampler
produced, converted row-for-row: the rendered caption is byte-identical to
the one used for the reported numbers.

```bash
python demo_lookalikes.py --base_model ... --lora ...
python demo_lookalikes.py --only 13.jpg --save_maps maps/ ...
```

## A note on how these were chosen

LOOKALIKES is staged as `<Subcategory>__<photo>.jpg`, and **the photo half of
that name does not uniquely identify a photograph**: `7`, `8`, `11`, `16` and
`17.jpg` each name two different images, one in the apple domain and one in
the pasta domain. Five basenames of 1,100, and 612 basenames are genuinely
shared by more than one category, so grouping on the basename looks right
almost always.

It was not right here. An earlier version of this bundle put a *Granny Smith
Apple* query, with its layout and its expected count of 56, on a photograph
of two spoons of pasta. Every stage downstream accepted it — the caption
rendered, the model ran, a density map came out with mass in both spoons.
