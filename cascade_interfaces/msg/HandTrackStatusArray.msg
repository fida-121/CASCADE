std_msgs/Header header
bool observation_valid
bool input_stale
bool tracking_uncertain
# Sticky diagnostic after a track is retired. Restart clears it; this does
# not authorize motion or prove that a person has left the workspace.
bool unresolved_loss
HandTrackStatus[] tracks
