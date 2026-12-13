# Golden-set codebook (label by hand, BEFORE looking at model output)

relevant: TRUE / FALSE
repeat_status: returned | did_not_return | will_return | will_not_return | first_time | unclear
need_trigger: planned_routine | reactive_breakdown | life_event | seasonal | self_care | unclear
next_need_handler: uc | local_provider | same_pro_direct | neighbour_family | whatsapp_society | other_app | diy | in_house_help | brand_service | postponed | none_mentioned
nothing_went_wrong: TRUE / FALSE / blank (not applicable)

primary_theme:
- T01_need_not_recurring: No new need within 90 days - Job was one-off or long-cycle (annual deep clean, painting); nothing else came up
- T02_next_need_unnoticed: Didn't notice the next service was due - Maintenance due (AC pre-summer, pest re-treatment, RO filter, salon cycle) but customer didn't realise or plan it
- T03_category_unaware: Didn't know UC does that - Associates UC with one category only; used someone else for a different need
- T04_out_of_mind: UC not top of mind at the moment of need - Forgot about UC / defaulted to habit when need arose
- T05_same_pro_offplatform: Went to the same professional directly - Took the professional's number and booked outside the app
- T06_local_default: Local provider / society is the default - Society plumber, local parlour, watchman's contact, neighbour referral handle it
- T07_small_job_mismatch: Job felt too small for the app - Minor fix, visit charge or minimum order makes app feel like overkill
- T08_price_value: Price / value perception - Too expensive vs local; pricing complaints (out of solution scope)
- T09_inconsistent_quality: Different pro each time, inconsistent quality - Unpredictable who comes; first great, next bad
- T10_same_pro_unavailable: Preferred professional not available - Wanted the same person, couldn't get them
- T11_slot_or_urgency: No slot when needed / urgent need - Availability, lead time, urgent breakdowns
- T12_cancel_noshow: Cancellations / no-show / delays - Pro cancelled, late, did not arrive
- T13_bill_shock_upsell: Bill shock / upsell / parts cost - Final bill higher than expected, add-ons pushed, unclear spare-part pricing
- T14_after_service_support: After-service issue & support friction - Warranty, redo, refund, chat-only support, unresolved complaints
- T15_app_booking_friction: App / booking friction - Hard to find service, reschedule, payment or UX issues
- T16_not_decision_maker: Someone else decides / handles it - Spouse, parent, landlord, society or maid manages the home
- T17_planned_habit: Planned, habitual use (returner driver) - Routine schedule, trusts the platform, books on a cadence
- T18_trust_delight: Trust & delight from a good job (returner driver) - Hygiene, professionalism, verified pros make them come back
- T19_diy_or_postpone: DIY / postpone / avoid - Lives with it, does it themselves, delays the job
- T20_in_house_help: In-house help covers it - Maid or cook covers cleaning; no need for an app
- T21_safety_privacy: Safety / privacy concerns - Strangers at home, women's safety, theft fears
- T22_life_event_one_off: One-off life event - Move-in/out clean, festival, wedding; not a recurring need
- T23_product_not_service: Product issue (Native RO / lock) - Problem is with a UC product, not a service visit
- T99_other: Other - Anything else