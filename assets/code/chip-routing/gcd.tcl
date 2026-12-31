# Run in the OpenROAD test directory, at git 8443f6ff39.
# Set RESULTS_DIR to a fresh directory and CASE to large, medium or small.
source helpers.tcl
source flow_helpers.tcl
source Nangate45/Nangate45.vars
set design gcd
set top_module gcd
set synth_verilog gcd_nangate45.v
set sdc_file gcd_nangate45.sdc
set global_place_density 0.62
switch -- $::env(CASE) {
  large  { set die_area {0 0 100.13 100.8}; set core_area {10.07 11.2 90.25 91} }
  medium { set die_area {0 0 78.09 79.8}; set core_area {10.07 11.2 68.21 70} }
  small  { set die_area {0 0 66.12 67.2}; set core_area {10.07 11.2 56.24 57.4} }
  default { error "CASE must be large, medium or small" }
}
proc cpu_count {} {return 2}
set start_ms [clock milliseconds]
source flow.tcl
puts "Flow ms: [expr {[clock milliseconds] - $start_ms}]"
puts "Final DRT violations: [detailed_route_num_drvs]"
report_worst_slack -max -digits 5
report_tns -digits 5
