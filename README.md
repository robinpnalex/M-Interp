# M- Interp

## Day 1

### TRANSFORMERLENS

library that allows us to take a look at the inner working or gpt2 via hooks
`blocks.0.attn.hook_k` is a specific hook

saving activations for a prompt
    ```logits, cache = model.run_with_cache("Famous computer mechanic Rahul")
    for key, value in cache.items():
        print(key, value.shape)```



### INDUCTION HEADS

if the model sees [a][b] in a prompt, it will manufacture a high relation bw a and b

for expample if `"Robin Alex is a great painter. Robin "` is the input then "Alex" will have a high logit(score)

where exactly does it store this information("Alex")?  -> 

### RESIDUAL STREAM PATCHING    

all info is tracked in residual stream, so if we can compare two slightly similar prompts we may be able to pinpoint wresidual stream) will tell us about the location of the diff in prompts.

how to do this:
``` 
run clean prompt
run corrupt prompt
run clean prompt again but at each layer swap(patch) the activations  of the corrupt prompt
if prediction flips to corrupt you will now know where the info lives
    ```
        def patch_residual_stream(activations, hook, layer="blocks.6.hook_resid_post", pos=5):
        # The residual stream dimensions are [batch, position, d_embed]
        activations[:, pos, :] = corrupt_cache[layer][:, pos, :]
        return activations

        # add_hook takes 2 args: Where to insert the patch,
        # and the function providing the updated activations
        model.add_hook("blocks.6.hook_resid_post", patch_residual_stream)
    ```
```


## Day 2
useful information tends to move rightward

![Residual stream plot](images/residstream.png)


## Day 3

### ATTENTION HEAD PATCHING

- attention head hooks

```
blocks.0.attn.hook_q ---> dim([batch, position, head, d_head])
batch - number of prompts/input
pos - position of token
head - which attention head(12)
d_head - size of each attention head
```

- attention score:
``` 
blocks.0.attn.hook_attn_scores[batch, head, dst, src] --- raw attention score for first block
dst - query
src - key


#calc:
k = cache["blocks.0.attn.hook_k"][0, 4, 1, :]
q = cache["blocks.0.attn.hook_q"][0, 5, 1, :]
k @ q / math.sqrt(model.cfg.d_head)
```
- attention prob after softmax:
```
blocks.0.attn.hook_pattern[batch, head, dst, src]
```

```blocks.0.attn.hook_pattern[batch, head, dst, src]```: Z vector 


- final residual stream output at each pos
```
blocks.0.attn.hook_result[batch, position, head, d_embed]
```

which __attention head__ in each layer causes information movement---> __ATTENTION HEAD PATCH__

![attention head patching](images/attentionheadstream.png)

but above thing patches all token positions at once

for more indepth/accurate analysis:

![attn head pos patching](/images/attentionpatchpos.png)

its clear that 1.1 and 1.6 are main heads responsible for moving info

### INTUITION

- Last token Alex = search query.
- Model scans earlier text to find which positions the pos lit up in earlier layer(for us pos 4,ie Alex).
- Once found, it checks which positons after that it lit up and sees that it is highly likely that this is the next token(Hart- pos5) that must be predicted.
- Then it outputs Hart at the end.

