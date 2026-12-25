# Print the last epoch index for which validation_average_jet_accuracy was logged,
# and its value.  Reads the tfevents file, NOT the checkpoint directory -- Lightning's
# ModelCheckpoint keeps only the top-k by accuracy, so "does epoch=N.ckpt exist" is
# unsatisfiable for any epoch that was not a top-k result.  That bug cost 11 h.
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
d, steps_per_epoch = sys.argv[1], int(sys.argv[2])
ea = EventAccumulator(d, size_guidance={'scalars': 0}); ea.Reload()
t = 'validation_average_jet_accuracy'
if t not in ea.Tags()['scalars']:
    print("NONE"); sys.exit(0)
s = ea.Scalars(t)[-1]
print("%d %.4f" % ((s.step + 1) // steps_per_epoch - 1, s.value))
