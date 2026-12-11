uint8 UNKNOWN=0
uint8 VISIBLE=1
uint8 OCCLUDED=2
uint8 LOST=3

uint32 tracking_id
uint8 state
string handedness
builtin_interfaces/Time last_observed_stamp
# Last FILTERED position, not necessarily the most recent raw measurement.
geometry_msgs/Point last_filtered_palm
# Only set for a short occlusion prediction. Never a measured landmark.
bool prediction_valid
geometry_msgs/Point predicted_palm
# Model-estimated per-axis standard deviation, NOT a validated safety bound.
float32 predicted_position_std
