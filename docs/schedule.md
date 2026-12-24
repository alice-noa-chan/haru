# When to remove the training reviewer

The [joint study](joint_results.md) found a small early gain after removing
the block-five reviewer. Measure dense predictions at every comparison.
Keep all eleven blocks. A zero strength skips the entire reviewer. A nonzero
strength scales its bounded hidden correction before the shared projection.

The primary comparison is cosine decay from 0.25 to zero against dense.
The first screen also tests constant 0.25, linear decay, a switch off
halfway through training and its reverse. With an even number of updates,
linear, cosine, early, late and constant 0.125 have the same total strength.
Test 0.5 as a larger dose. Two controls keep the quarter edit and either
read the final state or stop gradients from flowing back through the
block-five input. Stopping that gradient still trains the reviewer and
leaves the main dense path trainable.

Look for at least 0.01 lower unedited validation loss on both seeds.
Use a separate sample and longer training to check promising results.
A screen can identify candidates but cannot establish a leaderboard rank.
