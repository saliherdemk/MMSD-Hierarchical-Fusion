# Demo examples

| ID | Tweet text | Label | OCR | No OCR | Result |
|---|---|---|---|---|---|
| `861946619478110208` | `always remember , exposure can go both ways !  # art # artist # exposure` | sarcastic | 0.733 → sarcastic | 0.412 → not | correct with OCR |
| `877816574240972802` | `hell yeah !  # funny # sleepwell # dreamon # fail` | sarcastic | 1.000 → sarcastic | 1.000 → sarcastic | correct either way |
| `908340348807606274` | `today ’ s  shirt :` | not sarcastic | 0.039 → not | 0.016 → not | correct either way |
| `822225526987190272` | `when one of your bffs went into labor last night and you eventually figure out you have the wrong number for her husband .` | not sarcastic | 0.637 → sarcastic | 0.406 → not | wrong with OCR |
| `900535065507241986` | `cause # blackandwhite photos are # cool ...  # sofunny # newprofilepic` | sarcastic | 1.000 → sarcastic | 1.000 → sarcastic | no OCR text; correct either way |

The last example has no text in the image: the demo shows `[no text detected]` and still predicts sarcastic using the tweet, image regions, and attributes.
