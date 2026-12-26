# Third-party notices

The question sets in `data/questions/` contain questions and answers from two datasets, and the traces in
`data/traces/` were generated with a third-party model. Their licenses follow.

## GSM8K

`data/questions/answerable.json` and `data/questions/unanswerable.json` hold questions and answers from the GSM8K test
set (https://github.com/openai/grade-school-math); the unanswerable ones are cut to their last sentence.

```
MIT License

Copyright (c) 2021 OpenAI
```

## MATH and MATH-500

`data/questions/shift.json` holds questions and answers from MATH-500 (https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
the 500-problem subset of the MATH test set (https://github.com/hendrycks/math) used in OpenAI's PRM800K
(https://github.com/openai/prm800k).

```
MIT License

Copyright (c) 2021 Dan Hendrycks
```

```
MIT License

Copyright (c) 2023 OpenAI
```

## The MIT license text

Each copyright notice above comes with this permission notice:

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen3-0.6B

The reasoning texts, answers, log-probabilities and hidden states in `data/traces/` were generated with Qwen3-0.6B
(https://huggingface.co/Qwen/Qwen3-0.6B), released by the Qwen team under the Apache License 2.0
(https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE). The model itself is not included here.
