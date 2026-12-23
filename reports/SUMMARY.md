# Can you guess a home's energy rating without a survey?

In Ireland, a Building Energy Rating (BER) means paying an assessor to survey your home. I wanted to know how much of that rating you could work out for free, so I tested it on 1.4 million certificates from SEAI's national register.

I built three models. The first knows only what a property listing might say: type, year built, size and county. The second adds a short form a homeowner could fill in, with things like heating fuel and chimneys. The third gets everything the surveyor records. I trained them on certificates up to 2023 and tested them on 2025 and 2026.

The average errors, in kWh per square metre per year, were 66 for the listing, 52 with the homeowner form and 16 with the full survey. A B or C band is 75 wide. So free information can sort homes into rough groups, which could help decide who to survey first, but it can't replace the survey.

Two other results:

- The listing model barely beat a lookup table of typical ratings by home type and decade (66 against 70.5).
- SEAI changed its calculation method in May 2026, and the same home now tends to score better. A model trained before then is out of date until it is corrected on newer certificates.

I also built a small web app. On new certificates from October to December, its 90% ranges held 90% of the time. It also shows what upgrades typically do for similar homes. In the data, heat pumps go with the biggest drop in the rating of any single upgrade. That is a pattern across homes, not a promise for yours.

Code and full report: https://github.com/Kandarp-Joshi-007/ber-project

Contains SEAI data, CC BY 4.0.
