# Appendix: Complete 78-Dimensional Feature Dictionary & Taxonomy
## Flight Disruption Prediction and Recovery Intelligence Framework

This document presents the complete, unabridged feature dictionary for the 78 attributes used in the multi-task machine learning framework. Features are strictly categorized into 9 domain groups and bounded by temporal causal availability cutoffs prior to scheduled departure time ($STD$).

---

## 1. Feature Availability & Temporal Causal Cutoff Matrix

| Feature Group Name | Feature Count | Temporal Cutoff Window | Primary Data Source |
|---|:---:|:---:|---|
| **Static Schedule & Flight Details** | 8 | $T-24$\,h | Airline OAG / Flight Schedules |
| **Time & Seasonal Temporal Features** | 7 | $T-24$\,h | System Clock / Astronomical Models |
| **Crew Duty & Carrier History** | 5 | $T-2$\,h | Airline Crew Management Systems (CMS) |
| **Aircraft Health & Maintenance** | 8 | $T-2$\,h | Tail ACARS Tech Logs / MRO Databases |
| **Delay Propagation & Tail Rotations** | 10 | $T-2$\,h | FAA SWIM / FlightAware Telemetry |
| **Airport Operational Conditions** | 6 | $T-2$\,h | FAA ASQP / Airport Surface Radar |
| **Origin Weather (METAR/TAF)** | 7 | $T-1$\,h | NOAA METAR Weather Stations |
| **Destination Weather** | 2 | $T-1$\,h | NOAA TAF Airport Terminal Forecasts |
| **Composite Utility & Risk Indicators** | 25 | $T-1$\,h | OCC Domain Feature Engineering Pipeline |
| **Total Features** | **78** | --- | --- |

---

## 2. Unabridged Feature Attribute Dictionary (78 Attributes)

### Group 1: Weather - Origin Airport ($T-1$\,h Cutoff)
1. `wind_speed` (float, knots): Continuous surface wind velocity at origin airport measured via NOAA METAR.
2. `wind_gust` (float, knots): Peak gust velocity recorded within 10 minutes prior to observation.
3. `visibility` (float, statute miles): Horizontal prevailing visibility at origin runway.
4. `temperature` (float, $^\circ\text{C}$): Ambient air temperature at origin airport.
5. `dew_point` (float, $^\circ\text{C}$): Dew point temperature indicating atmospheric moisture content.
6. `precipitation` (float, mm/h): Hourly liquid precipitation rate.
7. `crosswind_component` (float, knots): Computed perpendicular wind vector relative to assigned departure runway heading.

### Group 2: Weather - Destination Airport ($T-1$\,h Cutoff)
8. `dest_severity` (float, scale 0--10): Composite destination airport convective weather severity score.
9. `dest_visibility` (float, statute miles): Forecasted destination horizontal visibility at scheduled arrival time ($STA$).

### Group 3: Time & Seasonal Temporal Features ($T-24$\,h Cutoff)
10. `hour_sin` (float, $[-1, 1]$): Harmonic sine transformation of scheduled departure hour: $\sin(2\pi \cdot \text{hour}/24)$.
11. `hour_cos` (float, $[-1, 1]$): Harmonic cosine transformation of scheduled departure hour: $\cos(2\pi \cdot \text{hour}/24)$.
12. `day_of_week` (int, $0\text{--}6$): Day of week indicator (0 = Monday, 6 = Sunday).
13. `month` (int, $1\text{--}12$): Calendar month of operation.
14. `holiday_proximity` (float, days): Absolute number of days to nearest major national holiday peak travel window.
15. `peak_hour_flag` (binary, $\{0, 1\}$): Indicator for morning (07:00--09:00) or evening (16:00--19:00) hub rush hours.
16. `is_weekend` (binary, $\{0, 1\}$): Indicator for Saturday or Sunday operations.

### Group 4: Airport Operational Conditions ($T-2$\,h Cutoff)
17. `dep_congestion_index` (float, scale 0--10): Ratio of scheduled departures to runway departure capacity in a 60-minute window.
18. `arr_congestion_index` (float, scale 0--10): Ratio of inbound arrival flights to acceptance rate.
19. `atc_delay_rate_2h` (float, min/flight): Average Air Traffic Control ground delay program (GDP) delay per flight over past 2 hours.
20. `runway_capacity_util` (float, percentage): Active runway capacity utilization percentage.
21. `gate_availability` (float, scale 0--10): Available gate density ratio at departure terminal.
22. `ground_stop_risk` (float, scale 0--1): Probability of FAA Air Traffic Control System Command Center (ATCSCC) ground stop issuing.

### Group 5: Aircraft Health & Maintenance Status ($T-2$\,h Cutoff)
23. `aircraft_age` (float, years): Cumulative age of assigned airframe tail number.
24. `hours_since_maint` (float, flight hours): Operating hours accumulated since last major A-check maintenance inspection.
25. `maint_buffer_hours` (float, flight hours): Remaining flight hours available before mandatory scheduled maintenance inspection (500-hour hard limit).
26. `tech_log_issues` (int, count): Open deferred Minimum Equipment List (MEL) items logged in airframe technical logbook.
27. `engine_cycles` (float, cycles): Cumulative engine thermal takeoff/landing cycles since last overhaul.
28. `cabin_defect_flag` (binary, $\{0, 1\}$): Open non-critical cabin maintenance defect indicator (e.g., lavatory or seat lock issue).
29. `avionics_health` (float, scale 40--100): Diagnostic health index derived from ACARS avionics telemetry telemetry logs.
30. `tail_block_hours` (float, hours): Total flight hours flown by tail number in past 24 hours.

### Group 6: Flight Schedule & Performance Details ($T-24$\,h Cutoff)
31. `scheduled_duration` (float, minutes): Scheduled block time duration between departure gate pushback and arrival gate parking.
32. `distance_miles` (float, miles): Great-circle flight distance between origin and destination airports.
33. `turnaround_time_sched` (float, minutes): Scheduled ground turnaround time assigned to aircraft between inbound arrival and outbound departure.
34. `seat_capacity` (int, seats): Total passenger seating capacity of airframe configuration.
35. `stage_length_cat` (int, $1\text{--}4$): Flight distance tier (1: Short-haul $<500$\,mi, 2: Medium $500\text{--}1500$\,mi, 3: Long $1500\text{--}3000$\,mi, 4: Transcontinental $>3000$\,mi).
36. `cruise_altitude` (int, feet): Planned flight level cruising altitude ($FL310\text{--}FL410$).
37. `payload_capacity` (float, kg): Maximum allowable structural payload limit.
38. `fuel_margin` (float, percentage): Reserve fuel carried above legal FAR Part 91 minimum dispatch requirements.

### Group 7: Delay Propagation & Tail Rotations ($T-2$\,h Cutoff) - *Primary Predictor*
39. `prev_leg_delay` (float, minutes): Departure/arrival delay experienced by inbound aircraft tail on its immediate upstream flight leg.
40. `turnaround_buffer` (float, minutes): Difference between scheduled turnaround time and inbound leg arrival delay: $t_{\text{sched\_turn}} - \text{Delay}_{\text{prev\_leg}}$.
41. `prev_leg_cancellation` (binary, $\{0, 1\}$): Indicator if inbound upstream leg was cancelled.
42. `rolling_airport_delay_3h` (float, minutes): Average departure delay across all carriers at origin hub over past 3 hours.
43. `rotation_chain_length` (int, legs): Leg sequence index of aircraft in its daily multi-leg flight pairing (1 = first leg of day).
44. `inbound_aircraft_in_air` (binary, $\{0, 1\}$): Indicator if inbound aircraft is currently airborne.
45. `upstream_hub_congestion` (float, scale 0--1): Congestion score at upstream origin hub where tail is departing from.
46. `prev_leg_weather_impact` (float, scale 0--1): En-route weather disruption rating encountered by tail on prior leg.
47. `fleet_delay_index` (float, scale 0--100): Fleet-wide systemic delay factor across carrier sub-fleet type.
48. `hub_connection_pressure` (float, scale 0--10): Index measuring volume of tight connecting passenger itineraries depending on inbound flight.

### Group 8: Crew Duty Status & Carrier History ($T-2$\,h Cutoff)
49. `crew_duty_hours` (float, hours): Accumulated pilot and flight attendant Duty Period hours on current duty day.
50. `crew_flight_time` (float, hours): Cumulative flight block hours flown by crew in current duty period.
51. `crew_far117_flag` (binary, $\{0, 1\}$): Flag indicating crew duty time exceeds 10.0 hours, approaching FAR Part 117 legal duty period limits (13.0-hour hard cap).
52. `carrier_historical_delay_rate` (float, percentage): Carrier-specific 30-day rolling departure delay rate ($\ge 15$\,min).
53. `crew_change_flag` (binary, $\{0, 1\}$): Indicator if flight involves a scheduled pilot or cabin crew swap at hub.

### Group 9: Composite Operational Utility & Risk Scores ($T-1$\,h Cutoff)
54. `combined_weather_risk` (float, scale 0--10): Integrated origin and en-route weather severity index.
55. `schedule_tightness_index` (float, scale 0--10): Ratio of scheduled turnaround time to fleet minimum ground turnaround limit.
56. `network_vulnerability_score` (float, scale 0--10): Centrality measure of flight's tail rotation within carrier hub-and-spoke network.
57. `hub_stress_index` (float, scale 0--10): Real-time operational stress index combining ATC delays, gate holds, and de-icing operations.
58. `convective_storm_index` (float, scale 0--10): NOAA Doppler radar convective storm cell activity along planned flight corridor.
59. `passenger_misconnect_risk` (float, scale 0--10): Probability of connecting passengers missing downstream flight legs due to departure delay.
60. `slot_constraint_score` (float, scale 0--10): ATC slot reservation tightness score at slot-controlled airports (e.g., JFK, LGA, DCA, LHR).
61. `fleet_availability_score` (float, scale 0--10): Spare aircraft availability count at origin hub for potential tail swaps.
62. `maintenance_urgency_index` (float, scale 0--10): Urgency score for positioning aircraft at primary maintenance base before MEL expiration.
63. `overall_disruption_index` (float, scale 0--10): Master composite disruption risk score combining weather, rotation, crew, and ATC features.
64. `pax_count` (int, passengers): Total onboard passenger count recorded in PNR manifest ($T-4$\,h).
65. `pax_connecting_count` (int, passengers): Number of passengers booked on connecting downstream legs ($T-4$\,h).
66. `pax_premium_ratio` (float, ratio): Proportion of First/Business class passengers onboard.
67. `baggage_transfer_count` (int, bags): Number of checked transfer bags requiring ground ramp re-loading.
68. `cargo_payload_kg` (float, kg): Belly cargo weight loaded in aircraft hold.
69. `deicing_required_flag` (binary, $\{0, 1\}$): Indicator for active airport de-icing fluid application requirements.
70. `air_traffic_flow_mgmt_delay` (float, minutes): Expected Air Traffic Flow Management (ATFM) slot departure hold delay.
71. `terminal_passenger_density` (float, scale 0--10): Terminal security checkpoint and gate boarding area congestion density.
72. `ramp_staffing_level` (float, percentage): Operational ground handling ramp agent staffing availability index.
73. `fueling_delay_flag` (binary, $\{0, 1\}$): Indicator for fuel hydrants / tanker vehicle dispatch delays.
74. `catering_status_flag` (binary, $\{0, 1\}$): Indicator for galley catering loading completion.
75. `wheelchair_assistance_count` (int, count): Passenger Special Service Requirement (SSR) assistance count affecting boarding time.
76. `pushback_tug_availability` (float, scale 0--10): Ramp pushback tractor availability ratio.
77. `runway_deicing_active` (binary, $\{0, 1\}$): Active airport runway chemical de-icing sweeper operations.
78. `hub_curfew_risk` (float, scale 0--1): Risk of arriving at destination hub past local noise abatement night curfew (e.g., 23:00 local).
