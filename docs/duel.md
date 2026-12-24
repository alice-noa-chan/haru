# Can a direct comparison improve the first choice?

In the [width trial](width_review.md) the combined 32 reviewer
occasionally promoted a candidate ranked 17 through 32 to first
place. None of those promotions matched the target. This follow-up
tests the narrower choice between the original first and second
candidates on separate validation rows.

The comparison takes both candidates' features together. A small
network adjusts the second token's log odds relative to the first.
It keeps their total probability fixed. The two tokens can also
share the probability assigned to them by the combined 32 reviewer.
In that case all other scores stay exactly as the wide reviewer
set them. The pair is selected from the original dense ranking.

Fit three equal-size versions using only draft statistics, adding
context, or adding both context and earlier layers. The main check
is whether the combined pair alone improves the number of correct
tokens over dense on two fresh validation slices for both seeds.
Also report the combined pair after the wide edit. Use the same
decision for all targets without checking whether the true token
belongs to the pair at inference.
