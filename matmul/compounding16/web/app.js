"use strict";
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const fmt=x=>x==null?"—":x.toLocaleString("en-US");
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const stamp=t=>new Date(t*1000).toISOString().slice(11,19);
const labels={copies:"Input copies",schedule:"Arithmetic order",windows:"Window search",boundary:"Index matching",allocation:"Address allocation",import:"Starting archive",panels:"Panel layouts",stitch:"Recombination",fresh:"New designs",prices:"Tier pricing",splice:"Section exchange",beam:"Beam search",trees:"Data placement",retime:"Copy timing"};
Object.assign(labels,{controls:"Matched trials",relay:"Input routes",team:"Paired inputs",short:"Local repair",cycle:"Joint refinement",portfolio:"Panel refinement",trade:"Storage exchange",pricetree:"Copy pricing"});
Object.assign(labels,{reductions:"Addition trees",coupled:"Inputs and sums",rust_windows:"Rust windows",rust_copies:"Rust copies",rust_schedule:"Rust scheduling",rust_stitch:"Rust joins",rust_joint:"Rust joint moves",rust_dots:"Rust reductions"});
Object.assign(labels,{rust_trio:"Rust inputs and sums",rust_pair:"Rust input and sum",rust_exchange:"Rust product swaps",rust_witness:"Controlled replay",rust_lab:"Rust experiments",rust_repair:"Rust local repair",rust_bundles:"Rust plan selection"});
Object.assign(labels,{rust_flow:"Tier exchanges",rust_allocate:"Exact allocation",rust_controls:"Matched Rust trials",rust_bridge:"Joining across tiers",rust_copy_controls:"Copy controls"});
Object.assign(labels,{rust_fresh:"Independent design",rust_exterior:"Remote tier changes",rust_retime:"Retiming with storage"});
Object.assign(labels,{rust_weave:"Combined trees",rust_priced:"Price-guided changes",rust_layout:"Layout search",rust_fragment:"Paired windows"});
Object.assign(labels,{rust_pivot:"Product assignments",rust_pivot_control:"Fixed product assignments"});
Object.assign(labels,{shelf_precursor:"Recovered schedule before repair",rust_fresh_shelf:"Independent tier repair"});
Object.assign(labels,{rust_pivot_chain:"Product swaps in sequence",rust_pivot_tier:"Swaps and storage",rust_pivot_time:"Optional transfers",rust_pivot_gaps:"Transfer timing",rust_pivot_repair:"Repairs after swaps",rust_shared:"Shared read costs",rust_fresh_priced:"Independent repricing"});
Object.assign(labels,{rust_order:"Instruction order",rust_order_full:"Order and input routes",rust_order_control:"Order controls",rust_order_seed:"Seed scheduling",rust_order_seed_full:"Full seed sweep",rust_order_sums:"Regrouping additions",rust_order_swap:"Equal-cost schedules",rust_order_remote:"Remote storage",rust_order_traffic:"Distant transfers",rust_order_copies:"Optional copies",rust_order_plus:"Copies and remote storage"});
Object.assign(labels,{rust_order_seed_chain:"Copy placement sweep",rust_order_fresh:"New design sweep"});
Object.assign(labels,{rust_map_controls:"Cost map experiment",rust_order_priced:"Pricing and order",rust_order_pricecheck:"Pricing on the seed",rust_order_wide:"Order and 140 values",rust_order_integral:"All 21-step windows",rust_order_relaxed:"Flexible prices",rust_order_large:"Long-range storage",rust_order_stream:"Incremental capacity",rust_order_distant:"Distant reassignments",rust_order_trial:"Alternative orderings",rust_order_repair:"Repairs after reordering"});
Object.assign(labels,{rust_lab_walk:"Fragment and joint search",rust_freshwalk:"Independent fragments",rust_blueprint:"Constructed layouts",rust_blueprint_refine:"Layout refinement",rust_forks:"Relay forks",rust_strip:"Changing row groups"});
Object.assign(labels,{rust_inventory:"Copy and sum lifetimes",rust_inventory_seed:"Seed lifetimes",rust_dot_alloc:"Addition reassignment"});
Object.assign(labels,{rust_carriers:"Input assignment",rust_migration:"Moving product groups",rust_templates:"Repeated schedules"});
Object.assign(labels,{rust_product_timing:"Product timing",rust_sum_timing:"Addition timing",rust_trees:"Whole input trees",rust_tree_slots:"Extra copy slots",rust_forks_split:"Fragment transfers"});
Object.assign(labels,{rust_relocate:"Product and sum shifts",rust_relocate_pairs:"Exchanging pairs",rust_relocate_seed:"Original product shifts",rust_relocate_tie:"Equal-cost product shifts",rust_flexible:"Flexible copy positions",rust_flexible_seed:"Flexible copies on seed",rust_flexible_tie:"Flexible neutral shifts",rust_motion:"Combined product shifts",rust_motion_split:"Shifts and fragments",rust_motion_fresh:"Independent shifts"});
Object.assign(labels,{rust_migrate_split:"Group and fragment moves",rust_motion_groups:"Shifts and group moves",rust_fresh_groups:"Independent groups",rust_roam:"Group moves across panels",rust_forks_motion:"Fragments and shifts"});
Object.assign(labels,{rust_regroup:"Regrouping after shifts",rust_regroup_roam:"Shifts and row assignment",rust_regroup_tie:"Equal-cost sum assignments",rust_regroup_seed:"Regrouping the seed",rust_optimal_trees:"Exact input alternatives",rust_tight:"Exact cost matches"});
Object.assign(labels,{rust_pressure:"Targeted group moves",rust_compact:"Compact schedules"});
Object.assign(labels,{rust_priority_controls:"Matched repair regions"});
Object.assign(labels,{rust_carry:"Crossing window boundaries",rust_pulse:"Timed product groups"});
Object.assign(labels,{rust_relay_paths:"Transfers between tiers",rust_blocks:"Whole reductions",rust_layout7:"7 + 9 layout",rust_layout8:"8 + 8 layout",rust_forecast:"Price-guided changes",rust_timed_areas:"Timed group repairs",rust_forks_split:"Fragment transfers"});
Object.assign(labels,{rust_pair_cases:"Paired schedule follow-ups",rust_unlock:"Repair tier conflicts",rust_residual:"Storage routes",rust_contract:"Copy compression",rust_retier:"Tier changes and groups",rust_handoff:"Sum transfers and allocation",rust_mobile:"Moving groups and sums"});
Object.assign(labels,{rust_moving_terms:"Moving terms and sums",rust_passage:"Sums on flexible tiers",rust_passage_staged:"Flexible tiers and groups",rust_partition:"Reassigning partial sums",rust_displace:"Freeing tier slots",rust_reroute:"Regrouping and allocation"});
Object.assign(labels,{rust_outside:"Storage exchanges",rust_permutation:"Reordering product groups",rust_outside_pairs:"Group order and storage"});
Object.assign(labels,{rust_mix_lines:"Line and storage changes",rust_projected:"Product sharing",rust_look_alias:"Recheck shared inputs",rust_look_batch:"Reprice window groups",rust_paired_debt:"Paired windows"});
Object.assign(labels,{rust_pool_beam:"Shared storage beam",rust_pool_long:"Long shared windows",rust_pool_double:"Two storage pairs"});
Object.assign(labels,{rust_rescan:"Focus on input reuse",rust_rescan_deep:"Wider search per window",rust_rescan_far:"Check 14 products",rust_rescan_varied:"Check varying widths",rust_recheck_controls:"Recheck controls",rust_revisit:"Recheck after repairs",rust_revisit_early:"Earlier repair replay",rust_revisit_final:"Final repair sweep",rust_revisit_wide:"Recheck wider windows",rust_late_flow:"Reassign live inputs",rust_sliding:"Variable repair regions",rust_hunt_late:"Final 768 products",rust_priced_fusions:"Combined program tests",rust_carrier_walk:"Reassigning inputs",rust_region_controls:"Product region comparison",rust_band_controls:"Region pilot",rust_vacancies:"Making space at column changes",rust_hunt:"Screening line pairs",rust_forests:"Paired sums on separate lines",rust_priorities:"Storage preferences",rust_parity:"Matching lines",rust_crossings:"Line and storage changes",rust_cross_parity:"Rescheduling and matching lines",rust_fusion:"Combining schedules"});
const scopeName=p=>p.relays?"Moves":p.routing==="Sites"?"Slots":p.routing==="Erase"?"Prune":p.routing==="Relink"?"Relink":p.routing==="Products"?"Inputs":p.regrouping?"Sums":"Fixed";
Object.assign(labels,{rust_ramps_matched:"Testing smoother prices",rust_ramp:"Choose among six prices",rust_ramp_edges:"Reprice near the ends",rust_ramp_joint:"Reprice copies and products",rust_ramp_turns:"Reprice and recheck",rust_ramp_plain:"Share input prices",rust_ramp_cross:"Reprice selected changes",rust_ramp_frontier:"Reprice two tiers",rust_ramp_rare:"Reprice uncommon patterns",rust_ramp_both:"Reprice a joint update",rust_ramp_flow:"Reprice input exchanges"});
Object.assign(labels,{"rust_bounded":"Nearby order changes","rust_bounded_ends":"Reorder near the ends","rust_bounded_sweep":"Cycle through four tier pairs","rust_bounded_walk":"Reorder and reprice","rust_bounded_deep":"Move by five places","rust_bounded_exchange":"Reorder and exchange tiers","rust_bounded_recheck":"Reorder and recheck","rust_bounded_mix":"Vary reordered tiers","rust_bounded_skew":"Vary advance and delay","rust_bounded_fork":"Reorder with a joint repair","rust_bounded_core":"Reorder tiers 1 and 2","rust_bounded_outer":"Switch tiers near the ends","rust_fresh_bounded":"Fresh design · change order"});
Object.assign(labels,{"rust_bounded_sum":"Reorder and regroup sums","rust_bounded_sum_ends":"Regroup at both ends","rust_bounded_sum_sweep":"Cycle tiers and regroup","rust_bounded_sum_walk":"Reprice and regroup","rust_bounded_sum_deep":"Regroup across five positions","rust_bounded_sum_exchange":"Reassign live sums","rust_bounded_sum_recheck":"Reorder sums and recheck","rust_bounded_sum_mix":"Regroup on varied tiers","rust_bounded_sum_skew":"Advance and delay sums","rust_bounded_sum_fork":"Regroup and replan copies","rust_bounded_sum_core":"Regroup tiers 1 and 2","rust_bounded_sum_outer":"Regroup outer schedules"});
Object.assign(labels,{"rust_order_grid":"Order and addition choices"});
Object.assign(labels,{"rust_level":"Minimum price variation","rust_level_edges":"Stable prices at both ends","rust_level_joint":"Reorder using stable prices","rust_level_turns":"Recheck with stable prices","rust_level_plain":"Price shared input groups","rust_level_cross":"Price selected changes","rust_level_frontier":"Reduce price changes on two tiers","rust_level_rare":"Reprice rare windows","rust_level_both":"Joint updates with stable prices","rust_level_flow":"Reprice input exchanges","rust_bounded_level":"Reorder with stable prices","rust_bounded_sum_level":"Reorder and reprice sums","rust_bounded_sum_slots":"Reorder sums and shared copies"});
Object.assign(labels,{"rust_detour":"Temporary cost increase","rust_detour_pairs":"Pay for two permutations","rust_detour_ends":"Reorder ends at a cost","rust_detour_large":"Try a larger permutation","rust_detour_target":"Recover a short swap","rust_detour_sums":"Pay for regrouped additions","rust_detour_neutral":"Equal-cost permutations","rust_detour_distant":"Try longer swaps","rust_detour_global":"Recover cost across all tiers","rust_detour_single":"Pay for a single window"});
Object.assign(labels,{"rust_detour_link":"Overlapping edits","rust_detour_link_edges":"Overlap near the ends","rust_detour_link_bridges":"Overlap with another copy","rust_detour_link_bypass":"Overlap and postpone loads","rust_detour_link_paid":"Two paid edits","rust_detour_link_pivot":"Overlap with larger shifts","rust_detour_link_wide":"Overlap wide regions","rust_detour_link_early":"Overlap after assignment","rust_detour_link_sweep":"Overlap across three tiers","rust_detour_link_fork":"Overlap at equal cost","rust_fresh_level":"Fresh design · stable prices","rust_fresh_link":"Fresh design · overlapping edits"});
Object.assign(labels,{"rust_bounded_sum_flex":"Swap operand sources","rust_bounded_sum_bridges":"Temporary input copies","rust_bounded_sum_bypass":"Postpone loads","rust_bounded_sum_hold":"Hold partial results","rust_bounded_sum_promote":"Promote arithmetic results","rust_bounded_sum_complete":"Joint order and placement","rust_bounded_sum_complete_edges":"Joint edits at both ends","rust_bounded_sum_complete_sweep":"Reorder on four tier pairs","rust_bounded_sum_complete_walk":"Joint edits and window search","rust_bounded_sum_complete_recheck":"Joint edits with a second pass","rust_bounded_sum_complete_deep":"Allow larger joint moves","rust_bounded_sum_complete_jump":"Joint edits on distant tiers"});
Object.assign(labels,{"rust_parents_61572":"Parent choice at 61,572","rust_parents_61573":"Parent choice at 61,573","rust_parents_61574":"Parent choice at 61,574","rust_parents_61576":"Parent choice at 61,576","rust_parents_61584":"Parent choice at 61,584","rust_parents_61586":"Parent choice at 61,586"});
Object.assign(labels,{"rust_bounded_sum_loan":"One shared slot","rust_bounded_sum_loan_pair":"Two shared slots","rust_bounded_sum_loan_short":"Short product lifetimes","rust_bounded_sum_loan_sum":"Products and sums","rust_bounded_sum_loan_raw":"Share an input slot","rust_bounded_sum_loan_ends":"Share near both ends","rust_bounded_sum_loan_last":"Share near the finish","rust_bounded_sum_loan_window":"Share in local windows","rust_bounded_sum_loan_pivot":"Retarget input loads","rust_bounded_sum_loan_spare":"Use a tier 4 vacancy","rust_bounded_sum_loan_promotion":"Move a partial sum","rust_bounded_sum_loan_two":"Share two higher tiers","rust_bounded_sum_loan_walk":"Share before a longer walk","rust_bounded_sum_loan_frontier":"Joint search with a shared slot"});
Object.assign(labels,{"rust_bounded_sum_loan_bands_swap":"Retarget nearby loads","rust_bounded_sum_loan_bands_supply":"Swap input sources","rust_bounded_sum_loan_bands_term":"Move short products","rust_bounded_sum_loan_bands_copies":"Revisit copy transfers","rust_bounded_sum_loan_bands_idle":"Use vacant slots","rust_bounded_sum_loan_bands_many":"Search 28 windows","rust_bounded_sum_loan_bands_edges":"Joint windows at both ends","rust_bounded_sum_loan_bands_short":"Reorder short regions","rust_bounded_sum_loan_bands_mix":"Share different inputs","rust_bounded_sum_loan_bands_two":"Two exterior tiers","rust_bounded_sum_loan_bands_free":"Uniform window sampling","rust_bounded_sum_loan_bands_sum":"Combine nearby sums"});
Object.assign(labels,{"rust_compact":"Minimize equal-cost copies"});
Object.assign(labels,{"rust_bounded_sum_rank_shift":"Change input assignments","rust_bounded_sum_rank_group":"Trade addition roles","rust_bounded_sum_rank_blend":"Change both input and sum assignments","rust_bounded_sum_rank_reach":"Reassign distant inputs","rust_bounded_sum_rank_width":"Change a load's read count","rust_bounded_sum_rank_outer":"Shift loads in both outer regions","rust_bounded_sum_rank_bridge":"Reroute through temporary storage","rust_bounded_sum_rank_hold":"Move pending products","rust_bounded_sum_rank_pair":"Retarget across tier pairs","rust_bounded_sum_rank_sweep":"Reorder tied operand choices","rust_bounded_sum_rank_bypass":"Avoid a copy on the first read","rust_bounded_sum_rank_ranks":"Vary operand order on ties"});
Object.assign(labels,{"rust_bounded_sum_jump_raw":"Longer input lifetimes","rust_bounded_sum_jump_sweep":"Reposition input copies","rust_bounded_sum_jump_term":"Move separated products","rust_bounded_sum_jump_pair":"Revisit distant uses","rust_bounded_sum_jump_match":"Retarget loads across a gap","rust_bounded_sum_jump_retire":"Advance a load","rust_bounded_sum_jump_later":"Postpone a load","rust_bounded_sum_jump_hold":"Hold a moving input","rust_bounded_sum_jump_joint":"Reassign distant operands","rust_bounded_sum_jump_bridge":"Bridge a gap with a copy","rust_bounded_sum_jump_new":"Move a product and an input","rust_bounded_sum_jump_free":"Move a single operation"});
Object.assign(labels,{"rust_fresh_jumps":"Fresh start · distant input uses","rust_fresh_rank":"Fresh start · addition assignments","rust_fresh_multi":"Fresh start · shared transfers","rust_fresh_park":"Fresh start · temporary input copies","rust_fresh_cover":"Fresh start · shared product windows"});
Object.assign(labels,{"rust_bounded_sum_jump_delayed":"Reorder delayed additions","rust_bounded_sum_jump_edges":"Reorder products sharing an input pair","rust_bounded_sum_jump_alias":"Exchange at an input’s last read","rust_bounded_sum_jump_handoff":"Change suppliers at retirement","rust_bounded_sum_jump_signals":"Combine order changes with input reuse","rust_bounded_sum_jump_sharing":"Reuse suppliers across tiers","rust_bounded_sum_loan_bands_delayed":"Store delayed additions in free slots","rust_bounded_sum_loan_bands_pivot":"Change suppliers near the first product","rust_bounded_sum_loan_bands_alias":"Use free slots near equivalent inputs","rust_bounded_sum_loan_bands_share":"Share slots near grouped products","rust_bounded_sum_loan_bands_remap":"Reassign inputs near shared slots","rust_bounded_sum_loan_bands_multiple":"Widen the search at shared reads"});
Object.assign(labels,{"rust_bounded_sum_multi_free":"Flexible slot across three tiers","rust_bounded_sum_multi_sum":"Reassign distant additions","rust_bounded_sum_multi_reuse":"Share two input suppliers","rust_bounded_sum_multi_move":"Relocate exterior carriers","rust_bounded_sum_multi_pair":"Two slots with different tier choices","rust_bounded_sum_multi_edges":"Extend shared input reads","rust_bounded_sum_multi_gaps":"Regroup separated sums","rust_bounded_sum_multi_raw":"Change long input lifetimes","rust_bounded_sum_multi_select":"Move input copies with their users","rust_bounded_sum_multi_skip":"Skip selected input loads","rust_bounded_sum_multi_swap":"Change exterior term order","rust_bounded_sum_multi_recheck":"Retry exchanged suppliers"});
Object.assign(labels,{"rust_bounded_sum_jump_park":"Add short-lived input copies","rust_bounded_sum_jump_tier3":"Move nearby tier 3 reads","rust_bounded_sum_jump_route":"Move both input suppliers","rust_bounded_sum_jump_reuse3":"Route products through new copies","rust_bounded_sum_jump_reuse4":"Route tier 4 products","rust_bounded_sum_jump_span":"Allow all intervening slots","rust_bounded_sum_jump_last":"Move the last input read","rust_bounded_sum_jump_extra":"Try temporary carriers on higher tiers","rust_bounded_sum_jump_parked":"Join direct reads after a shift","rust_bounded_sum_jump_source":"Change overlapping suppliers","rust_bounded_sum_jump_handover":"Reassign a mobile supplier","rust_bounded_sum_jump_spare":"Choose new supplier lifetimes"});
Object.assign(labels,{"rust_bounded_sum_shelf_broad":"Extra storage tiers","rust_bounded_sum_shelf_source":"Copies across three tiers","rust_bounded_sum_shelf_sum":"Partial sums across tiers","rust_bounded_sum_shelf_retire":"Storage at the last read","rust_bounded_sum_shelf_out":"Final output placement","rust_bounded_sum_shelf_trail":"Trace copies back to sums","rust_bounded_sum_shelf_late":"Late transfers and earlier sums","rust_bounded_sum_shelf_cover":"Overlapping raw reads","rust_bounded_sum_shelf_detour":"Temporary tier exchange","rust_bounded_sum_shelf_repair":"Repair a two-point detour","rust_bounded_sum_shelf_pair":"Two simultaneous transfers","rust_bounded_sum_shelf_term":"Move a product with its sum"});
Object.assign(labels,{rust_exchanged_adjacent:"Repair a product exchange",rust_exchanged_carried:"Repair a sum exchange",rust_exchanged_control:"Paired exchange control"});
Object.assign(labels,{"rust_twist":"Permute products and reassign storage","rust_inner":"Swap two contraction indices","rust_after_inner":"Reorder after swapping indices"});
Object.assign(labels,{"rust_smooth":"Smooth storage prices","rust_smooth_turns":"Smooth prices and recheck","rust_smooth_edges":"Smooth prices at the ends","rust_smooth_plain":"Smooth prices without aliases","rust_smooth_frontier":"Smooth prices on two tiers","rust_smooth_joint":"Joint copy and window prices","rust_joint_frontier":"Joint copies and order","rust_smooth_similar":"Smooth prices near past wins","rust_smooth_relays":"Recheck temporary transfers","rust_smooth_both":"Compare two price methods","rust_smooth_sets":"Smooth prices on repair subsets","rust_smooth_sparse":"Reprice tight windows"});
Object.assign(labels,{"rust_similar":"Match five past repairs","rust_similar_plain":"Match after line changes","rust_similar_ends":"Match near either end","rust_similar_edits":"Match before repricing","rust_similar_sparse":"Favor tight storage","rust_similar_cross":"Compare input lifetimes","rust_similar_frontier":"Match after two-tier changes","rust_similar_only":"Rank by resemblance alone","rust_similar_rare":"Try unfamiliar windows"});
Object.assign(labels,{"rust_sets_all":"Keep all neutral repairs","rust_sets_tiers":"Reprice all repairs","rust_sets_bands":"Group repairs by position","rust_sets_interleave":"Alternate repairs","rust_sets_copies":"Select by copy count","rust_sets_cross":"Sample and reprice","rust_sets_cycle":"Adjust four tier pairs","rust_sets_half":"Keep half the repairs","rust_sets_plain":"Sample an unpriced walk"});
Object.assign(labels,{rust_ends_matched:"Testing the ends of the schedule",rust_turns_matched:"Matched early checks",rust_turns_isolate:"Reconstruct early edits"});
Object.assign(labels,{"rust_turns":"Recheck consecutive edits","rust_turns_even":"Uniform window control","rust_turns_edits":"Recheck before pricing","rust_turns_deep":"Deep rechecks","rust_turns_wide":"Wide rechecks","rust_turns_quick":"Short rechecks","rust_turns_edges":"Recheck start and end","rust_turns_relays":"Recheck sum transfers","rust_turns_plain":"Recheck shared inputs","rust_turns_pack":"Recheck competing repairs","rust_turns_frontier":"Recheck joint assignments","rust_turns_controls":"Early recovery controls","rust_corpus_early":"Archive scans · first products","rust_corpus_late":"Archive scans · last products","rust_corpus_groups":"Archive scans · repeated inputs","rust_corpus_wide":"Archive scans · wider windows","rust_corpus_extra":"Archive scans · transfers"});
Object.assign(labels,{"rust_bands":"Repairs by region","rust_fresh_hunt":"Fresh design search","rust_fused_repairs":"Repair combined plans","rust_layout7_lab":"7 + 9 panel design","rust_layout8_lab":"8 + 8 panel design","rust_project_controls":"Sharing controls","rust_project_factors":"Eight matched variants","rust_project_priced":"Pricing shared inputs","rust_project_rescan":"Recheck shared inputs","rust_retired":"Exchange last uses","rust_strands":"Group input reads","rust_trimmed":"Prune copy paths","rust_unseen":"New input patterns","rust_corpus":"Archive window scan","rust_pack_core":"Target changed regions","rust_pack_priced":"Price local changes","rust_pack_alias":"Reuse existing copies","rust_pack_unseen":"New input combinations","rust_pack_strands":"Group adjacent reads","rust_pack_matrix":"Match rows and columns","rust_pack_rotate":"Rotate input lines","rust_pack_jitter":"Vary repair widths","rust_pack_flow":"Joint storage repairs","rust_pack_focus":"Focus on one region","rust_matrix_lines":"Match input assignments","rust_price_lines":"Select by local cost","rust_look_priced":"Recheck priced moves","rust_project_begin":"First 768 products","rust_strand_rescan":"Revisit grouped reads","rust_look_unseen":"Recheck new patterns"});
const label=k=>esc(labels[k]||k.replace(/^rust_/,"").replaceAll("_"," ").replace(/^./,ch=>ch.toUpperCase()));
const title=k=>esc(k[0].toUpperCase()+k.slice(1));
const sum=(list,field)=>list.reduce((v,r)=>v+(r[field]||0),0);
const amount=n=>n===0?"0":(n<0?"−":"+")+fmt(Math.abs(n));
const status=(k,word)=>'<span class="status '+esc(k)+'">'+esc(word)+'</span>';
const link=(key,text)=>'<button data-open="'+key+'">'+esc(text)+'</button>';
let model=null,mode="near",byTime=true,paused=false,busy=false,points=[],focusKey="";
let showAllLanes=false;
let page=1,asof=0,historyKey="",version=0,timer;
const themeKey="sutro16.theme", systemDark=matchMedia("(prefers-color-scheme: dark)");
let themeChoice;
try { themeChoice=localStorage.getItem(themeKey); } catch { /* Storage is optional. */ }
function applyTheme(){
  const dark=themeChoice==="dark" || (themeChoice!=="light" && systemDark.matches);
  document.documentElement.dataset.theme=dark?"dark":"light";
  $("#theme").setAttribute("aria-pressed",String(dark));
  $("#theme").title=dark?"Switch to light theme":"Switch to dark theme";
  if(model)redraw();
}
$("#theme").onclick=()=>{
  themeChoice=document.documentElement.dataset.theme==="dark"?"light":"dark";
  try { localStorage.setItem(themeKey,themeChoice); } catch { /* Keep this tab's choice. */ }
  applyTheme();
};
systemDark.addEventListener("change",applyTheme);
window.addEventListener("storage",e=>{
  if(e.key===themeKey || e.key===null){themeChoice=e.newValue;applyTheme();}
});
applyTheme();
Object.assign(labels,{rust_tied_orders:"Revisiting tied orders",rust_fresh_ledger:"Independent sum repairs"});
const studiesById={throughput:"Rust speed",swaps:"Checking a proposed swap",adjacent:"Swap bounds",orders:"All orders in a short block",rotations:"Three-instruction rotations",conflict:"Repairing the storage conflict",witness:"Equal-cost edits",permutations:"Product permutations",parents:"Parent selection",earlyEdits:"One-point repairs",layers:"Window replay",factors:"Search variants",turns:"Temporary changes",rescan:"Second passes",regions:"Where to search",repairs:"Six wins replayed",priority:"Proof-guided repairs",policies:"Region sampling",focusStudy:"Cost map experiment",copyPairs:"Priced vs random",treeStudy:"Copy placement",placementGrid:"Combined savings",transfers:"Input and sum transfers",coverage:"Paired move limits",displacement:"How far to move",movement:"Timing candidates",clockStudy:"Execution order",exactStudy:"Exact checks",sweeps:"Adding copies",case:"Recombination",thresholds:"Uphill steps",cold:"Independent start",comparison:"Panel layouts",refinement:"Layout refinement",routes:"Input reuse",paired:"Neutral changes",energy:"Energy breakdown",verification:"Verification",proofs:"Price certificates",starts:"Starting programs",method:"Research method"};
let jumpTarget="";
function evidenceMenu(){
 const select=$("#evidenceJump");
 if(!select||$("#evidence").hidden||!model)return;
 const ids=Object.keys(studiesById).filter(id=>document.getElementById(id)&&!document.getElementById(id).hidden);
 const key=ids.join("-");
 if(select.dataset.items!==key){
   select.dataset.items=key;
   select.innerHTML='<option value="">All studies</option>'+ids.map(id=>'<option value="'+id+'">'+studiesById[id]+'</option>').join("");
 }
 const wanted=location.hash.slice("#evidence/".length);
 select.value=ids.includes(wanted)?wanted:"";
 if(jumpTarget && select.value===jumpTarget){
   const el=document.getElementById(jumpTarget);
   jumpTarget="";
   requestAnimationFrame(()=>el.scrollIntoView({block:"start"}));
 }
}
if($("#evidenceJump")){
 $("#evidenceJump").onchange=e=>{location.hash=e.target.value?"evidence/"+e.target.value:"evidence";};
 $("#evidenceTop").onclick=()=>window.scrollTo(0,0);
}
function view(){
  const deep=/^#program\/([a-f0-9]{64})$/.exec(location.hash);
  if(deep)inspect(deep[1]);
  jumpTarget=location.hash.startsWith("#evidence/")?location.hash.slice(10):"";
  const target=location.hash==="#layouts/trials"?"layouts":Object.hasOwn(studiesById,jumpTarget)?"evidence":/^#path(\/[a-f0-9]{64})?$/.test(location.hash)?"path":/^#matrix(\/[a-f0-9]{64})?$/.test(location.hash)?"matrix":["activity","layouts","evidence"].includes(location.hash.slice(1))?location.hash.slice(1):"overview";
  $$("main>section").forEach(s=>s.hidden=s.id!==target);
  $$("nav a").forEach(a=>a.classList.toggle("current",a.hash==="#"+target));
  if(model)redraw();
  if(model)matrixView.update(model);
  if(model)pathView.update(model);
  if(target==="activity")historyTable();
  if(target==="layouts")layoutView.show();
  window.scrollTo(0,0);
  if(target==="evidence"){priorityStudy();walkStudies();parentStudy();evidenceMenu();}
}
function formatCosts(p){
  const palette={copy:"var(--copy)",mul:"var(--mul)",add:"var(--add)",sub:"var(--sub)",output:"var(--output)"};
  const names={copy:"Copies",mul:"Multiplications",add:"Additions",sub:"Subtractions",output:"Output reads"};
  const types=Object.keys(names).filter(k=>p.costs[k]);
  return '<div class="stripe">'+types.map(k=>'<div style="background:'+palette[k]+';flex:'+p.costs[k]+'"></div>').join("")+'</div>'+
    types.map(k=>'<div class="minor"><span><i class="swatch" style="background:'+palette[k]+'"></i>'+names[k]+' <span class="quiet"> × '+fmt(k==="output"?256:p.operations[k])+'</span></span><b>'+fmt(p.costs[k])+'</b></div>').join("")+
    '<div class="minor"><strong>Total weighted reads</strong><strong>'+fmt(p.score)+'</strong></div>';
}
function table(rows){
 if(!rows.length)return '<p class="empty">No evaluations match this view yet.</p>';
 return '<table><thead><tr><th>UTC</th><th>Direction</th><th>Change tested</th><th>Cost</th><th>Δ parent</th><th>Result</th></tr></thead><tbody>'+rows.map(r=>{
   const diff=r.prior==null||r.score==null?null:r.score-r.prior;
   let badge=r.status==="record"?status("rec","New best"):r.status==="accepted"?status(diff<0?"rec":"",diff<0?"Improved":"Verified"):status(r.status,title(r.status));
   return '<tr '+(r.child?'data-open="'+r.child+'"':'')+'><td>'+stamp(r.ts)+'</td><td>'+label(r.lane)+'</td><td>'+esc(r.note)+(r.error?'<div>'+esc(r.error)+'</div>':'')+'</td><td>'+(r.child?link(r.child,fmt(r.score)):'—')+'</td><td class="'+(diff<0?"good":"quiet")+'">'+(diff==null?"—":amount(diff))+'</td><td>'+badge+'</td></tr>';
 }).join("")+'</tbody></table>';
}
async function historyTable(){
 if(!model || $("#activity").hidden)return;
 const direction=model.lanes.find(r=>r.lane===$("#byLane").value);
 $("#laneNote").hidden=!direction;
 if(direction)$("#laneNote").innerHTML='<b>'+label(direction.lane)+'</b> '+status(direction.status,title(direction.status))+'<p>'+esc(direction.note)+'</p>';
 if(page===1)asof=model.asof;
 const params=new URLSearchParams({lane:$("#byLane").value,state:$("#byState").value,
    q:$("#query").value.trim(),page,asof}).toString();
 if(historyKey===params)return;
 const token=++version;
 historyKey=params;
 try{
  const res=await fetch("/api/history?"+params,{signal:AbortSignal.timeout(9000)});
  if(!res.ok)throw Error();
  const r=await res.json();
  if(token!==version)return;
  const start=(r.page-1)*r.size;
  $("#history").innerHTML=table(r.rows);
  $("#meta").textContent=(r.rows.length?fmt(start+1)+"–"+fmt(start+r.rows.length)+" of ":"")+fmt(r.total)+" matching evaluations";
  $("#newer").disabled=$("#newer2").disabled=r.page===1;
  $("#older").disabled=$("#older2").disabled=start+r.rows.length>=r.total;
  $(".pager").hidden=r.total<=r.size;
 }catch{
  if(token!==version)return;
  historyKey="";
  $("#meta").textContent="Unable to load evaluation history. Retrying on refresh.";
 }
}
function filterChanged(){page=1;historyTable();}
function turnPage(d){page=Math.max(1,page+d);historyTable();window.scrollTo(0,0);}
$("#newer").onclick=$("#newer2").onclick=()=>turnPage(-1);
$("#older").onclick=$("#older2").onclick=()=>turnPage(1);
$("#query").oninput=()=>{clearTimeout(timer);timer=setTimeout(filterChanged,180);};
let selectedGroup=null;
function policies(){
 const all=model?.controls?.policies||[];
 $("#policies").hidden=!all.length;
 if(!all.length)return;
 $("#policyCount").textContent=all.length+" / 100 groups";
 const names=["Uniform","Cost-guided","Uniform","Cost-guided"];
 const options=i=>'<span>'+(i<2?'No':'Yes')+'</span><span>'+names[i]+'</span>';
 $("#policyMeans").innerHTML='<div class="compare"><b>Exchange</b><b>Windows</b><b>Hits</b><b>Avg. saved</b>'+
   names.map((_,i)=>{
     const gains=all.map(g=>g.cost-g.answers[i][0]);
     const avg=gains.reduce((x,y)=>x+y,0)/all.length;
     return options(i)+'<span>'+gains.filter(x=>x>0).length+'</span><strong class="'+(avg>0?'good':'')+'">'+avg.toFixed(2)+'</strong>';
   }).join("")+'</div>';
 const active=all.find(g=>g.group===selectedGroup)||all[0];
 $("#policyParent").innerHTML='Group '+active.group+' · '+link(active.parent,fmt(active.cost));
 $("#policyRun").innerHTML='<div class="compare"><b>Exchange</b><b>Windows</b><b>Final</b><b>Saved</b>'+
    active.answers.map(([fee,key],i)=>options(i)+link(key,fmt(fee))+'<span class="'+(fee<active.cost?'good':'')+'">'+fmt(active.cost-fee)+'</span>').join("")+'</div>';
 $("#policySeed").textContent="Seed "+active.seed+". Select a cost to inspect its program.";
 $("#prevGroup").disabled=$("#nextGroup").disabled=all.length<2;
}
function shiftGroup(step){
 const all=model.controls.policies;
 const pos=Math.max(0,all.findIndex(g=>g.group===selectedGroup));
 selectedGroup=all[(pos+step+all.length)%all.length].group;
 policies();
}
$("#prevGroup").onclick=()=>shiftGroup(-1);
$("#nextGroup").onclick=()=>shiftGroup(1);
let focusVersion="";
const focusMethods=["Uniform","Local cost","Cost map","Copy share"];
function focusRow(){
 const choices=model.controls.focus;
 const item=choices.find(v=>v.group===Number($("#focusCase").value))||choices[0];
 if(!item)return;
 $("#focusSeed").innerHTML="Start "+link(item.parent,fmt(item.cost))+" · Seed "+item.seed;
 $("#focusResult").innerHTML='<div class="compare"><b>Priority</b><b>Final</b><b>Saved</b><b>vs. uniform</b>'+
   item.answers.map(([score,key],i)=>{
     const delta=score-item.answers[0][0];
     return '<span>'+focusMethods[i]+'</span>'+link(key,fmt(score))+'<span>'+fmt(item.cost-score)+'</span><span class="'+(delta<0?'good':'')+'">'+(i?amount(delta):'—')+'</span>';
   }).join("")+'</div>';
}
$("#focusCase").onchange=focusRow;
function focusStudy(){
 const list=model.controls.focus||[];
 $("#focusStudy").hidden=!list.length;
 if(!list.length)return;
 const signature=list.map(r=>r.group).join();
 if(signature===focusVersion)return;
 focusVersion=signature;
 const input=$("#focusCase"),prev=input.value;
 input.replaceChildren(...list.map(r=>new Option("Run "+r.group,r.group)));
 if(prev&&list.some(r=>String(r.group)===prev))input.value=prev;
 $("#focusCount").textContent=list.length+" / 200 runs";
 $("#focusMeans").innerHTML='<div class="compare"><b>Priority</b><b>Avg. saved</b><b>Wins</b><b>Losses</b>'+
  focusMethods.map((k,i)=>{
    const saved=list.reduce((s,r)=>s+r.cost-r.answers[i][0],0);
    const gaps=list.map(r=>r.answers[i][0]-r.answers[0][0]);
    return '<span>'+k+'</span><strong>'+(saved/list.length).toFixed(2)+'</strong><span>'+(i?gaps.filter(x=>x<0).length:'—')+'</span><span>'+(i?gaps.filter(x=>x>0).length:'—')+'</span>';
  }).join("")+'</div>';
 $("#focusNote").textContent=(list.length===200?"All 40 related parents have five runs.":"Only completed runs contribute to these provisional averages.")+" Select a score to inspect its program.";
 focusRow();
}
let sweepVersion="";
function sweepDraw(){
 const runs=model.controls.sweeps;
 const [a,b]=runs;
 const n=Number($("#sweepStep").value),count=a.count;
 const start=a.path[0].score, top=Math.max(1,start-Math.min(a.path.at(-1).score,b.path.at(-1).score));
 const x=j=>(20+570*j/count).toFixed(2),y=fee=>(134-(start-fee)*117/top).toFixed(2);
 const chart=$("#sweepChart"),marks=["var(--muted)","var(--blue)"];
 let svg='<svg aria-hidden="true" viewBox="0 0 600 148" preserveAspectRatio="none">';
 let values="",description=[];
 for(const val of [0,top/2,top])svg+='<path d="M20 '+y(start-val)+' H590" stroke="var(--line)" stroke-dasharray="4,3"/>';
 for(const [j,run] of [a,b].entries()){
   const step=run.path.filter(t=>t.window<=n).at(-1);
   const route=run.path.map((p,i)=>(i?' H'+x(p.window)+' V':'M20 ')+y(p.score)).join('')+" H590";
   svg+='<path d="'+route+'" stroke="'+marks[j]+'" stroke-width="2.7" fill="none" vector-effect="non-scaling-stroke" />';
   const label=j?"Extra copies":"Existing copies";
   values+='<span><i class="swatch" style="background:'+marks[j]+'"></i>'+label+'</span>'+link(step.sha,fmt(step.score))+'<b>'+fmt(start-step.score)+' saved</b>';
   description.push(label+" saved "+fmt(start-step.score));
 }
 svg+='<path d="M'+x(n)+' 6 V142" stroke="var(--ink)" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>';
 chart.innerHTML=svg;
 chart.setAttribute("aria-label",description.join(". ")+" after "+fmt(n)+" windows.");
 $("#sweepCount").textContent=fmt(n)+" / "+fmt(count)+" windows";
 $("#sweepResult").innerHTML=values;
}
$("#sweepStep").oninput=sweepDraw;
function sweeps(){
 const list=model.controls.sweeps||[];
 $("#sweeps").hidden=list.length!==4;
 if(list.length!==4)return;
 const version=list.map(x=>x.path.at(-1).sha).join("");
 if(version===sweepVersion)return;
 sweepVersion=version;
 $("#sweepChecks").innerHTML='<div class="compare"><b>Program</b><b>Windows</b><b>Copy sites</b><b>Saved</b>'+
   list.slice(2).map(run=>link(run.path[0].sha,fmt(run.path[0].score))+'<span>'+fmt(run.count)+'</span><span>'+fmt(run.slots)+'</span><span>'+fmt(run.path[0].score-run.path.at(-1).score)+'</span>').join("")+'</div>';
 const input=$("#sweepStep");
 input.max=String(list[0].count);
 input.value=input.max;
 sweepDraw();
}
let timingSource="";
function timingStudy(){
 const rows=model.controls.timing||[];
 $("#treeStudy").hidden=!rows.length;
 if(!rows.length)return;
 const picker=$("#treeCase");
 const source=rows.map(c=>c.proof).join(".");
 if(source!==timingSource){
   timingSource=source;
   $("#treeCount").textContent=fmt(rows.length)+" verified tests";
   picker.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+fmt(r.score)+' · '+esc(r.title)+'</option>').join("");
   picker.selectedIndex=Math.max(0,rows.findIndex(r=>r.score===61644&&r.best<r.score));
   picker.onchange=timingStudy;
 }
 const r=rows[Number(picker.value)];
 const names={copy:"Copies",mul:"Products",add:"Additions",output:"Outputs"};
 const entries=Object.keys(names);
 const largest=Math.max(1,...entries.map(k=>Math.abs(r.after[k]-r.before[k])));
 const delta=r.best-r.score;
 const bar=d=>'<i aria-hidden="true" class="cashTrack"><em style="width:'+Math.abs(d)*49/largest+'%;'+(d<0?'right:50%;background:var(--green)':'left:50%;background:var(--output)')+'"></em></i>';
 $("#treeDelta").innerHTML=delta?'<strong class="good">'+fmt(-delta)+' saved</strong>':'Same cost';
 $("#treeFees").innerHTML='<div class="compare"><b>Read</b><b>Before</b><b>After</b><b>Change</b>'+
   entries.map(k=>{
    const d=r.after[k]-r.before[k];
    return '<span><i class="swatch" style="background:var(--'+k+')"></i>'+names[k]+'</span><span>'+fmt(r.before[k])+'</span><span>'+fmt(r.after[k])+'</span><span class="feeMove">'+bar(d)+'<strong class="'+(d<0?'good':'')+'">'+amount(d)+'</strong></span>';
   }).join("")+'</div>';
 const val=r.lower.split("/").map(Number), lower=val[0]/(val[1]||1);
 $("#treeOutcome").innerHTML='<div class="minor">Verified cost<span>'+link(r.parent,fmt(r.score))+' → '+link(r.child,fmt(r.best))+'</span></div>'+
   '<div class="minor">New slots used<b>'+fmt(r.used)+' of '+fmt(r.sites)+'</b></div>'+
   '<div class="minor">Copies removed<b>'+fmt(r.removed)+' of '+fmt(r.copies)+'</b></div>'+
   '<div class="minor"><span>Exact bound <b>'+fmt(lower)+'</b></span><a download href="/study/'+r.proof+'.json">Certificate ↓</a></div>';
 const shift=r.args.indexOf("--distance");
 const memo=r.tested?"Rust priced "+fmt(r.tested)+" possible placements and kept "+fmt(r.sites)+" for the joint search.":r.name==="everyMul-61639"?"The search offered a slot before each product operand unless a neighboring copy already served that input.":shift!==-1?"Potential copy times are shifted by "+r.args[shift+1]+" instructions from an original copy.":r.sites?"Additional slots are immediately before selected products.":"Only original copy slots are available.";
 $("#treeDetail").textContent=memo+(Number.isInteger(lower)?"":" Read costs are integers, so this bound rounds up to "+fmt(Math.ceil(lower))+".");
}
let copyVersion="";
function placementStudy(){
 const rows=model.controls.copy_pairs||[];
 $("#copyPairs").hidden=!rows.length;
 const version=rows.map(c=>c.proof).join(".");
 if(!rows.length || version===copyVersion)return;
 copyVersion=version;
 const guided=rows.filter((_,i)=>!(i%2));
 const controls=rows.filter((_,i)=>i%2);
 const better=r=>r.best<r.score;
 $("#pairIntro").textContent="The guided search improved "+guided.filter(better).length+" of "+guided.length+" programs on its first solve. Random placement improved "+controls.filter(better).length+". Each pair tried the same number of extra copies at different times.";
 const limit=Math.max(1,...rows.map(r=>r.score-r.ceiling));
 const bar=r=>{
   const saved=r.score-r.best;
   const gap=r.best-r.ceiling;
   return '<span class="saveBar"><i aria-hidden="true"><em style="width:'+100*saved/limit+'%"></em><em style="width:'+100*gap/limit+'%"></em></i>'+fmt(saved)+'</span>';
 };
 $("#copyChoice").innerHTML='<div><b>Start</b><b>Guided</b><b>Random</b></div>'+
     guided.map((r,i)=>'<button type="button" aria-pressed="false" aria-label="Start at '+fmt(r.score)+', guided saved '+(r.score-r.best)+', random saved '+(r.score-controls[i].best)+'"><strong>'+fmt(r.score)+'</strong>'+bar(r)+bar(controls[i])+'</button>').join("");
 const buttons=$$("#copyChoice button");
 function choose(i){
   buttons.forEach((b,j)=>b.setAttribute("aria-pressed",j===i?"true":"false"));
   const a=guided[i],b=controls[i];
   const render=r=>'<span>'+(r.seed===null?"Guided":"Random")+'</span>'+link(r.child,fmt(r.best))+'<a href="/study/'+r.proof+'.json" title="Download the lower bound certificate" download>'+fmt(r.ceiling)+' ↓</a><span>'+fmt(Math.round(r.elapsed))+' s</span>';
   $("#copyPairStats").innerHTML='<div class="row"><strong>Starting program</strong>'+link(a.parent,fmt(a.score))+'</div>'+
    '<div class="compare"><b>Selection</b><b>Cost</b><b>Bound</b><b>Solve</b>'+render(a)+render(b)+'</div>'+
    '<div class="minor">Times screened<b>'+fmt(a.tested)+'</b></div><div class="minor">Slots offered per run<b>'+fmt(a.sites)+'</b></div>';
   $("#copyPairNote").textContent="Each bound rounds up to an integer and applies only to the offered slots and fixed arithmetic. "+
    (a.capped?"The guided run hit its time limit during integer recovery.":"Both costs reach their respective bounds.");
 }
 buttons.forEach((b,i)=>b.onclick=()=>choose(i));
 choose(0);
}
let exactSource="";
function exactStudy(){
 const rows=model.controls.tight||[],host=$("#exactStudy");
 if(!host)return;
 host.hidden=!rows.length;
 if(!rows.length)return;
 const picker=$("#exactCase"),variant=$("#exactVariant");
 const key=rows.map(r=>r.proof).join(".");
 if(exactSource!==key){
   exactSource=key;
   picker.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+fmt(r.score)+' → '+fmt(r.goal)+(r.witness?' · attained':' · ruled out')+'</option>').join("");
   $("#exactCount").textContent=fmt(rows.length)+" tests";
   picker.onchange=variant.onchange=exactStudy;
 }
 const r=rows[Number(picker.value)], mode=variant.value;
 const version=r.proof+mode+r.goal;
 if(host.dataset.choice===version)return;
 host.dataset.choice=version;
 const stat=(l,v)=>'<div class="minor"><span>'+l+'</span><b>'+v+'</b></div>';
 const bound=String(r.bound??r.goal).split("/").map(Number);
 const floor=bound[0]/(bound[1]||1);
 const minimum=r.minimum??r.best;
 $("#exactStats").innerHTML=stat("Starting program",link(r.parent,fmt(r.score)))+
   stat("Additional copy slots",fmt(r.sites))+stat("Price bound",fmt(floor))+
   (minimum===r.best?"":stat("Proved lower limit",fmt(minimum)))+
   stat(minimum===r.best?"Lowest attainable cost":"Best found",link(r.child||r.witness||r.parent,fmt(r.best)));
 $("#exactLinks").innerHTML='<a download href="/study/'+r.proof+'.json">Prices ↓</a>'+
   (r.witness?'<a download href="/ir/'+r.witness+'.ir">Program ↓</a>':'<a download href="/lrat/'+r[mode]+'.lrat.gz">LRAT proof ↓</a>');
 variant.hidden=!!r.witness;
 if(r.witness){
   $("#exactTitle").textContent="Reproduced from a known solution";
   $("#exactCheck").innerHTML=stat("Verified score",link(r.witness,fmt(r.best)))+
       stat("Savings",fmt(r.score-r.best))+'<a href="#path/'+r.witness+'">View the program’s history →</a>';
   $("#exactNote").textContent="This control supplies the known choices and checks that Rust can reconstruct the exact program at the price bound.";
 }else{
   const a=r[mode+"_check"];
   $("#exactTitle").textContent="Target ruled out";
   $("#exactCheck").innerHTML=stat("Logical clauses",fmt(a.clauses))+stat("Clauses needed by this proof",fmt(a.sources))+
     stat("Derived clauses",fmt(a.added))+stat("Propagation steps",fmt(a.steps));
   $("#exactNote").textContent=(mode==="lrat"?"No optional pruning. ":"Pruning removed "+fmt(a.removed)+" choices. ")+
     (r.goal>floor?"The test allows "+fmt(r.goal-floor)+" above the price bound. ":"")+
     "The checker replayed every proof step. This applies to the selected schedule. "+
     (minimum===r.best?"Moving arithmetic can improve the score.":"A gap of "+fmt(r.best-minimum)+" remains.");
 }
}
let priorityData=null,loadingPriority=false;
function priorityCase(){
 const batch=Number($("#priorityBatch").value),i=Number($("#priorityCase").value);
 const r=priorityData[batch][i];
 const m=/^(\d+)-(\d+) --boost (\d+)/.exec(r.arms[0].region);
 const titles=["Targeted","No bonus","Shifted"];
 $("#priorityRun").innerHTML='<div class="minor">Starting cost'+link(r.parent,fmt(r.cost))+'</div>'+
    r.arms.map((a,j)=>'<div class="minor"><span>'+titles[j]+' · '+fmt(a.passes)+' pass'+(a.passes===1?"":"es")+'</span>'+link(a.sha,fmt(a.score))+'</div>').join("");
 $("#priorityInfo").textContent="Seed "+r.seed+". The targeted run gives "+m[3]+"× weight to starts from "+fmt(Number(m[1]))+" through "+fmt(Number(m[2])-1)+".";
}
function priorityBatch(){
 const batch=Number($("#priorityBatch").value),runs=priorityData[batch];
 const counts=["Targeted","No bonus","Shifted"].map((name,i)=>{
    const costs=runs.map(r=>r.cost-r.arms[i].score);
    return {name,hits:costs.filter(v=>v>0).length,saved:costs.reduce((a,b)=>a+b,0)};
 });
 const peak=Math.max(1,...counts.map(c=>c.hits));
 $("#priorityCount").textContent=fmt(runs.length)+" matched sets";
 $("#priorityTable").innerHTML='<div class="compare"><b>Bonus</b><b>Improved</b><b>Saved</b>'+
   counts.map((c,i)=>'<span>'+c.name+'</span><span class="priorityHit"><i style="width:'+100*c.hits/peak+'%;background:'+(i===0?"var(--blue)":"var(--muted)")+'"></i><strong>'+fmt(c.hits)+'</strong></span><span>'+fmt(c.saved)+'</span>').join("")+'</div>';
 const margin=runs.map(r=>r.arms[1].score-r.arms[0].score);
 const win=margin.filter(v=>v>0).length,loss=margin.filter(v=>v<0).length;
 $("#priorityNote").textContent="Targeted vs no bonus produced "+fmt(win)+" wins, "+fmt(margin.length-win-loss)+" ties and "+fmt(loss)+" losses. Savings are summed over separate runs.";
 const casePick=$("#priorityCase");
 casePick.innerHTML=runs.map((r,i)=>'<option value="'+i+'">Set '+fmt(i+1)+' · '+fmt(r.cost)+(r.arms.some(a=>a.score<r.cost)?" ↓":"")+'</option>').join("");
 const chosen=runs.findIndex(r=>batch?r.arms[0].score<r.arms[1].score:r.seed===85430577);
 casePick.selectedIndex=Math.max(0,chosen);
 priorityCase();
}
async function priorityStudy(){
 const host=$("#priority");
 if(!host||!model?.priority||$("#evidence").hidden||priorityData||loadingPriority)return;
 loadingPriority=true;
 try{
  const req=await fetch("/api/priority",{signal:AbortSignal.timeout(9000)});
  if(!req.ok)throw Error("priority data unavailable");
  priorityData=await req.json();
  $("#priorityBatch").onchange=priorityBatch;
  $("#priorityCase").onchange=priorityCase;
  priorityBatch();
  host.hidden=false;
  evidenceMenu();
 }catch{priorityData=null;host.hidden=true}
 finally{loadingPriority=false}
}
function placementGrid(){
 const r=model.controls.placement_grid,card=$("#placementGrid");
 if(!card)return;
 card.hidden=!r;
 if(!r||card.dataset.ready)return;
 const grid=$("#placementCells"),a=r.cells;
 const choices=[["treeStudy","treeCase","timing"],["transfers","transferCase","transfers"],["exactStudy","exactCase","tight"],["transfers","transferCase","transfers"]];
 const cell=i=>'<td><button type="button" aria-pressed="false" data-cell="'+i+'">'+fmt(a[i].score)+'</button></td>';
 grid.innerHTML='<tr><th scope="row">Original slots</th>'+cell(0)+cell(1)+'</tr><tr><th scope="row">'+fmt(r.sites)+' extra slots</th>'+cell(2)+cell(3)+'</tr>';
 const pick=i=>{
    const row=a[i],level=Number(i)&2;
    const gain=r.score-row.score;
    const m=(l,v)=>'<div class="minor"><span>'+l+'</span>'+v+'</div>';
    $$("#placementCells button").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.cell)===i)));
    $("#placementFacts").innerHTML=m("Recovered program",link(r.parent,fmt(r.score)))+m("Selected minimum",link(row.child,fmt(row.score)))+m("Weighted reads saved","<b>"+fmt(gain)+"</b>");
    const sumBenefit=a[level].score-a[level+1].score;
    $("#placementText").textContent=(level?"With "+fmt(r.sites)+" extra times":"With only the original copy times")+", letting sums move saves "+fmt(sumBenefit)+" more weighted reads. "+(i===2?"A checked SAT proof rules out "+fmt(row.score-1)+".":"The checked price bound equals the program score.");
    const [section,id,group]=choices[i];
    $("#placementProof").onclick=()=>{
      const k=model.controls[group].findIndex(x=>x.proof===row.proof);
      if(k<0)return;
      $("#"+id).value=String(k);
      if(group==="tight")$("#exactVariant").value="lrat";
      ({tight:exactStudy,timing:timingStudy,transfers:transferStudy})[group]();
      location.hash="evidence/"+section;
    };
 };
 const x=a[0].score-a[2].score,y=a[0].score-a[1].score,combined=a[0].score-a[3].score;
 $("#placementDetail").textContent="Relative to "+fmt(a[0].score)+", the changes save "+fmt(x)+" and "+fmt(y)+" separately. Together they save "+fmt(combined)+". The individual savings overlap.";
 grid.onclick=e=>{
    const b=e.target.closest("[data-cell]");
    if(b)pick(Number(b.dataset.cell));
 };
 pick(3);
 card.dataset.ready="1";
}
function transferStudy(){
 const rows=model.controls.transfers||[],host=$("#transfers");
 if(!host)return;
 host.hidden=!rows.length;
 if(!rows.length)return;
 const picker=$("#transferCase"),key=rows.map(r=>r.proof).join(".");
 if(picker.dataset.source!==key){
    picker.dataset.source=key;
    picker.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+esc(r.title)+'</option>').join("");
    const featured=rows.findIndex(r=>r.unlimited&&r.best<r.score);
    if(featured>=0)picker.value=String(featured);
    picker.onchange=transferStudy;
    $("#transferCount").textContent=fmt(rows.length)+" checked runs";
 }
 const r=rows[Number(picker.value)];
 if(host.dataset.choice===r.proof)return;
 host.dataset.choice=r.proof;
 const signed=v=>v<0?"−"+fmt(-v):v>0?"+"+fmt(v):"0";
 const stat=(l,v)=>'<div class="minor"><span>'+l+'</span><b>'+v+'</b></div>';
 $("#transferStats").innerHTML=stat("Starting program",link(r.parent,fmt(r.score)))+
     (r.sites?stat("Extra copy slots",fmt(r.sites)):"")+
     stat("Sum copies",r.counts[0]+" → "+r.counts[1])+
     stat("Change in all copies",signed(r.copy_change))+
     stat("Integer lower bound",'<span title="'+esc(r.lower)+'">'+fmt(r.ceiling)+'</span>')+
     stat(r.best===r.ceiling?"Minimum in this test":"Best checked cost",link(r.child,fmt(r.best)));
 $("#transferFile").href="/study/"+r.proof+".json";
 const moves=r.moves,card=$("#transferCard");
 $("#transferNav").hidden=moves.length<2;
 let index=0;
 const draw=i=>{
    if(!moves.length){
        card.innerHTML='<div class="muted">No partial sums moved in the checked program.</div>';
        return;
    }
    index=(i+moves.length)%moves.length;
    const m=moves[index];
    const label="C["+Math.floor(m.output/16)+", "+(m.output%16)+"]";
    card.innerHTML='<div class="transferTop"><b>'+label+'</b><span>'+m.terms+' of 16 terms</span></div>'+
        '<div class="transferFlow"><b>Tier '+m.source+'</b><span>→</span><b>Tier '+m.dest+'</b></div>'+
        '<div class="muted">Copy at step '+fmt(m.step)+' · after product '+fmt(m.rank)+'</div>';
    $("#transferIndex").textContent="Transfer "+(index+1)+" of "+moves.length;
 };
 $("#transferPrev").onclick=()=>draw(index-1);
 $("#transferNext").onclick=()=>draw(index+1);
 draw(0);
 const total=r.best-r.score;
 $("#transferFees").innerHTML=[["Copy",r.delta.copy],["Mul",r.delta.mul],["Add",r.delta.add],["Output",r.delta.output],["Total",total]].map(([label,v])=>
    '<span>'+label+'<b class="'+(v<0?'good':'')+'">'+signed(v)+'</b></span>').join("");
 const description=r.scope==="raw"?"Only input values may move during their lifetime.":r.scope==="both"?"Both inputs and sums may move during their lifetime.":r.owners.length?"Sums may move for "+r.owners.length+" selected outputs.":"Sums may move for all 256 outputs.";
 const inputs=r.unlimited?" Copies of "+fmt(r.forks)+" inputs can be made at any time, with no limit on simultaneous copies beyond available space.":r.forks?" Up to two copies can coexist for "+fmt(r.forks)+" selected inputs at any time.":r.input_paths?" Each input can also use one moving copy in place of its original tree.":"";
 const screened=r.sites?(r.batches?" Two scans evaluated "+fmt(r.tested)+" placements in total. Their lists of "+r.batches.map(fmt).join(" and ")+" positions gave "+fmt(r.sites)+" distinct options on "+fmt(r.selected_inputs)+" inputs.":" The search screened "+fmt(r.tested)+" options and selected "+fmt(r.sites)+" on "+fmt(r.selected_inputs)+" inputs.")+(r.used!=null?" One valid placement uses "+fmt(r.used)+" added slots and skips "+fmt(r.removed)+" old copies.":""):"";
 $("#transferNote").textContent=description+inputs+screened+" Charges include all changes to the program. Output indices start at zero.";
 inputEffects(r);
}
function displacementStudy(){
 const host=$("#displacement"),grid=model.controls.order_grid||[];
 host.hidden=!grid.length;
 if(!grid.length)return;
 const key=grid.map(g=>g.steps.at(-1).child).join(".");
 if(host.dataset.choice===key)return;
 host.dataset.choice=key;
 const select=$("#orderStart"),slider=$("#orderRadius");
 const labels=["Server","Independent","First","Fewer copies"];
 select.innerHTML=grid.map((g,i)=>'<option value="'+i+'">'+fmt(g.before)+' · '+labels[i]+'</option>').join("");
 const n=grid[0].steps.length/2;
 $("#orderTotal").textContent=fmt(n*2*grid.length)+" verified runs";
 slider.max=n-1;
 slider.value=Math.min(4,n-1);
 const stat=(l,a,b)=>'<span>'+l+'</span><span>'+a+'</span><span>'+b+'</span>';
 function draw(){
   const i=Number(slider.value),g=grid[Number(select.value)];
   const pair=g.steps.slice(2*i,2*i+2),[fixed,free]=pair;
   const shift=fixed.radius;
   const amount=shift+" "+(shift===1?"place":"places");
   $("#orderValue").textContent=shift?"±"+amount:"No shift";
   slider.setAttribute("aria-valuetext",shift?amount+" earlier or later":"No shift");
   $$("#orderBars button").forEach((el,k)=>el.setAttribute("aria-pressed",String(k===i)));
   const row=(l,f)=>stat(l,...pair.map(f));
   $("#orderTable").innerHTML="<b>Result</b><b>Fixed</b><b>Regroup</b>"+
     row("Cost",r=>link(r.child,fmt(r.score)))+
     row("Saved",r=>fmt(g.before-r.score))+
     row("Moved",r=>fmt(r.histogram.slice(1).reduce((a,b)=>a+b,0)))+
     row("New copies",r=>fmt(r.copies.copies))+
     row("Transitions",r=>fmt(r.counts.transitions))+
     row("Time",r=>r.seconds.toFixed(2)+" s");
   const extra=fixed.score-free.score;
   $("#orderSummary").innerHTML=(extra?"Regrouping saved "+fmt(extra)+(extra===1?" more point. ":" more points. "):"Both options cost the same. ")+
     "Each search replaced "+fmt(fixed.counts.erased)+" internal copies from "+link(g.parent,fmt(g.before))+". Select a cost to inspect its program.";
 }
 function setup(){
   const g=grid[Number(select.value)],gain=g.steps.map(r=>g.before-r.score);
   const max=Math.max(...gain),first=g.steps.find(r=>r.score<g.before);
   $("#orderBest").textContent="Best saving "+fmt(max);
   $("#orderBars").classList.toggle("flat",max===0);
   $("#orderBars").dataset.caption="All "+fmt(g.steps.length)+" runs cost "+fmt(g.before)+ ".";
   $("#orderBars").innerHTML=Array.from({length:n},(_,i)=>{
     const shift=g.steps[2*i].radius,save=gain.slice(2*i,2*i+2);
     const label="Shift "+shift+" places. Fixed saves "+save[0]+". Regrouping saves "+save[1]+".";
     return '<button type="button" aria-label="'+label+'" title="'+label+'"><span>'+
       save.map(v=>'<i style="height:'+Math.max(1,100*v/Math.max(1,max))+'%"></i>').join("")+'</span><b>'+shift+'</b></button>';
   }).join("");
   $$("#orderBars button").forEach((el,k)=>el.onclick=()=>{slider.value=k;draw();});
   $("#orderHint").textContent="Choose a shift limit below the bars. "+(first?
    (first.radius?"The first saving appears at "+first.radius+(first.radius===1?" place.":" places."):"Storage changes alone save points here."):"Every tested limit tied the starting score.");
   draw();
 }
 select.onchange=setup;
 slider.oninput=draw;
 setup();
}
function coverageStudy(){
 const items=model.controls.coverages||[model.controls.projected_cover,model.controls.coverage].filter(Boolean),host=$("#coverage");
 host.hidden=!items.length;
 if(!items.length)return;
 const scopeId=x=>x.selected===60?String(x.score):x.score+"-"+x.selected+(x.selected===96&&x.sites?"-sites":"");
 const select=$("#coverParent"),ids=items.map(scopeId).join(".");
 if(select.dataset.items!==ids){
   select.dataset.items=ids;
   select.innerHTML=items.map(x=>'<option value="'+scopeId(x)+'">'+fmt(x.score)+' · '+x.selected+' pairs · ≤'+(x.moves_per_input||1)+' per input'+(x.sites?' · '+fmt(x.sites)+' sites':'')+'</option>').join("");
   select.onchange=coverageStudy;
   $("#coverSelection").hidden=items.length<2;
 }
 const r=items.find(x=>scopeId(x)===select.value)||items[0];
 const key=r.proofs.join(".");
 if(host.dataset.choice===key)return;
 host.dataset.choice=key;
 function cost(bound){
   const [numerator,denominator=1]=bound.split("/").map(Number);
   return numerator/denominator;
 }
 const n=r.cases.length,excluded=r.cases.filter(([v])=>v===null).length;
 $("#coverage h2").textContent="Can "+fmt(r.selected)+" paired moves lower the cost?";
 $("#coverExclusions").textContent=excluded?" A dash marks a case that exceeds the limit per input.":"";
 const remaining=r.score-Math.ceil(cost(r.initial));
 $("#coverTotal").textContent=fmt(r.tested)+" shifts screened";
 host.classList.toggle("compactCases",n<=16);
 $("#coverHeading").textContent="All "+fmt(n)+" cases";
 $("#coverRange").textContent="Each switch moves a product and its following addition together. The other "+fmt(r.selected-r.width)+" pairs remain free to move.";
 $("#coverIntro").innerHTML="The first calculation left room to save "+fmt(remaining)+(remaining===1?" point on ":" points on ")+link(r.parent,fmt(r.score))+". Fixing "+r.width+" moves gives "+n+" cases. "+(r.sites?"The search also allows "+fmt(r.sites)+" extra places to copy inputs. ":"")+(excluded?fmt(excluded)+" cases exceed the allowed shifts per input. ":"")+"The verified bounds rule out a saving in every allowed case. Other moves and orders remain open.";
 $("#coverBits").innerHTML=r.bits.map(([gap,op,out,rank])=>
  '<button class="moveChoice" type="button" aria-pressed="false" title="Move the pair starting at operation '+op+' to the gap after operation '+gap+'"><span>Product '+fmt(rank)+'</span><b>C['+Math.floor(out/16)+', '+out%16+']</b><span class="switchLabel"></span></button>').join("");
 const bits=$$("#coverBits button");
 const increments=r.cases.map(([bound])=>bound===null?null:Math.ceil(cost(bound))-r.score);
 $("#coverGrid").innerHTML=increments.map((delta,i)=>delta===null?
  '<button type="button" class="excluded" aria-label="Case '+(i+1)+', exceeds shift limit" aria-pressed="false">–</button>':
  '<button type="button" class="extra'+Math.min(4,delta)+'" aria-label="Case '+(i+1)+', lower bound '+fmt(r.score+delta)+'" aria-pressed="false">'+(delta?"+":"")+delta+"</button>").join("");
 const squares=$$("#coverGrid button");
 $("#coverDomain").textContent="The "+fmt(r.selected)+" pairs give "+fmt(BigInt(r.legal))+" possible patterns with at most "+(r.moves_per_input===3?"three shifted reads":r.moves_per_input===2?"two shifted reads":"one shifted read")+" per input. Some choices may be impossible to fit in memory. Rust grouped the choices by shared inputs and outputs, then evaluated "+r.proofs.length+" price tables. An independent calculation reproduced every bound.";
 const field=(title,value)=>'<div class="minor"><span>'+title+'</span><b>'+value+'</b></div>';
 let mask=0;
 function show(active){
   mask=active;
   bits.forEach((b,i)=>{
    const on=!!(mask&(1<<i));
    b.setAttribute("aria-pressed",String(on));
    b.querySelector(".switchLabel").textContent=on?"Moved":"In place";
   });
   squares.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===mask)));
   const [bound,choice]=r.cases[mask];
   $("#coverIndex").textContent="Case "+(active+1)+" of "+n;
   $("#coverFile").hidden=bound===null;
   if(bound===null){
     $("#coverFile").removeAttribute("href");
     $("#coverReadout").innerHTML=field("Case", "Excluded")+field("Reason","Too many shifts on one input")+field("Allowed per input",r.moves_per_input||1);
     return;
   }
   $("#coverReadout").innerHTML=field("Price table",choice+1+" of "+r.proofs.length)+field("Exact bound",esc(bound))+field("Minimum integer cost", "≥ "+fmt(r.score+increments[mask]));
   $("#coverFile").href="/study/"+r.proofs[choice]+".json";
 }
 bits.forEach((b,i)=>b.onclick=()=>show(mask^(1<<i)));
 squares.forEach((b,i)=>b.onclick=()=>show(i));
 $("#coverReset").onclick=()=>show(0);
 show(0);
}
function movementStudy(){
 const rows=model.controls.movement||[],host=$("#movement");
 host.hidden=!rows.length;
 if(!rows.length)return;
 const key=rows.map(r=>r.proof+(r.follow?.runs||0)).join(".");
 if(host.dataset.choice===key)return;
 host.dataset.choice=key;
 const controls=rows.slice(0,3),cases=rows.slice(3,7),adjacent=rows[7];
 $("#nearMove").hidden=!adjacent;
 if(adjacent){
  const late=cases.find(x=>x.conditions.every(v=>v>0));
  const order=[["Copy 152","Pair 69","Copy 153"],["Copy 152","Copy 153","Pair 69"]];
  const change=v=>v<0?"−"+fmt(-v):v>0?"+"+fmt(v):"0";
  $("#adjacentCases").innerHTML=[adjacent,late].map((r,i)=>
   '<article><div class="row"><span>'+(i?"After":"Before")+' copy 153</span>'+link(r.child,fmt(r.best))+'</div>'+
   '<div class="opStrip">'+order[i].map(op=>'<span'+(op==="Pair 69"?' class="moved"':'')+'>'+op+'</span>').join('<i>→</i>')+'</div>'+
   '<div class="row"><small>Mul '+change(r.delta.mul)+' · Add '+change(r.delta.add)+'</small><a download href="/study/'+r.proof+'.json" aria-label="Download bound '+(i?"after":"before")+' copy 153">Bound ↓</a></div></article>'
   ).join("");
 }
 $("#movementTotal").textContent=fmt(sum(controls,"tested"))+" shifts screened";
 const names={sum:"Additions",mul:"Products",carry:"Pairs"};
 const cells=r=>'<div class="scanLine">'+r.map(v=>'<span>'+v+'</span>').join("")+'</div>';
 $("#moveScans").innerHTML=cells(["Ranked moves","Tested","Best cost"])+controls.map(r=>
   cells(['<a href="/study/'+r.proof+'.json" title="Download prices for '+names[r.kind]+'" download>'+names[r.kind]+' ↓</a>',fmt(r.tested),fmt(r.best)])).join("");
 const pair=controls[2],parts=pair.lower.split("/").map(Number);
 $("#moveGap").innerHTML='The paired test gave a lower bound of <b>'+fmt(parts[0]/(parts[1]||1))+'</b>. That solution moved fractions of products 69 and 877. Choosing a whole move or keeping each one in place gives four cases.';
 const toggles=cases[0].ranks.map((rank,i)=>{
    const y=i===0?"4, 6":"9, 7";
    return '<button type="button" class="moveChoice" aria-pressed="false"><span>Product '+fmt(rank)+'</span><b>C['+y+']</b><span class="switchLabel"></span></button>';
 });
 $("#moveControls").innerHTML=toggles.join("");
 const buttons=[...$("#moveControls").querySelectorAll("button")], active=[true,false];
 const show=()=>{
  buttons.forEach((b,i)=>{
   b.setAttribute("aria-pressed",String(active[i]));
   b.querySelector(".switchLabel").textContent=active[i]?"Moved":"In place";
  });
  const r=cases.find(x=>x.conditions.every((v,i)=>(v>0)===active[i]));
  const field=(title,value)=>'<div class="minor"><span>'+title+'</span><b>'+value+'</b></div>';
  $("#moveResult").innerHTML=field("Starting program",link(r.parent,fmt(r.score)))+
      field("Exact lower bound",fmt(r.ceiling))+field("Verified program",link(r.child,fmt(r.best)));
  const signed=x=>x<0?"−"+fmt(-x):x>0?"+"+fmt(x):"0";
  $("#moveBill").innerHTML=[["Copy",r.delta.copy],["Mul",r.delta.mul],["Add",r.delta.add],["Output",r.delta.output],["Total",r.best-r.score]].map(([label,v])=>
    '<span>'+label+'<b class="'+(v<0?'good':'')+'">'+signed(v)+'</b></span>').join("");
  $("#moveProof").href="/study/"+r.proof+".json";
  const follow=$("#moveFollow");
  follow.hidden=!r.follow;
  if(r.follow){
    const {runs,scores}=r.follow;
    const counts=new Map(scores);
    const atStart=counts.get(r.score)||0;
    follow.innerHTML='<div class="minor"><strong>After further repairs</strong><b>'+fmt(atStart)+' / '+fmt(runs)+' at '+fmt(r.score)+'</b></div>'+
      '<div class="followGrid">'+[0,1,2].map(d=>{
        const cost=r.score+d,n=counts.get(cost)||0;
        return '<span>'+fmt(cost)+'<b>'+fmt(n)+'</b><i style="width:'+100*n/runs+'%"></i></span>';
      }).join("")+'</div><p class="muted">Same seeds and limits in every case. The follow-ups can change the positions of both pairs again.</p>';
  }
 };
 buttons.forEach((b,i)=>{b.onclick=()=>{active[i]=!active[i];show()}});
 show();
}

function clockStudy(){
 const rows=model.controls.clocks||[],host=$("#clockStudy");
 if(!host)return;
 host.hidden=!rows.length;
 if(!rows.length)return;
 const picker=$("#clockCase"),key=rows.map(r=>r.proof).join(".");
 if(picker.dataset.source!==key){
    picker.dataset.source=key;
    picker.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+esc(r.title)+'</option>').join("");
    picker.onchange=clockStudy;
    const tests=rows.reduce((s,r)=>s+(r.tested||0),0);
    $("#clockCount").textContent=fmt(tests)+" moves screened";
 }
 const r=rows[Number(picker.value)];
 if(host.dataset.choice===r.proof)return;
 host.dataset.choice=r.proof;
 const stat=(l,v)=>'<div class="minor"><span>'+l+'</span><b>'+v+'</b></div>';
 const val=v=>{const [a,b]=v.split("/").map(Number);return a/(b||1)};
 const solved=r.best===r.ceiling||r.crossing;
 $("#clockStats").innerHTML=stat("Starting program",link(r.parent,fmt(r.score)))+
     stat("Alternate times",fmt(r.sites))+
     (r.whole?"":stat("Interval bound",fmt(val(r.interval))))+
     stat("Complete reduction bound",fmt(val(r.lower)))+
     stat(solved?"Lowest cost in this test":"Best checked cost",link(r.child,fmt(r.best)));
 $("#clockFile").href="/study/"+r.proof+".json";
 const label=r.carry?"A product and its next addition move together.":r.products?"A multiplication can move if both inputs reach its new position.":"An addition can move between other operations for the same output.";
 const inputs=r.trees?"The solver can rebuild or remove input copies at existing slots.":"Input copies and their connections stay fixed.";
 const proof=$("#clockProof");
 proof.hidden=!r.crossing;
 $("#clockChart").hidden=!r.ranks;
 if(r.ranks){
    $("#clockModel").innerHTML='<strong>Where the '+fmt(r.selected)+' choices fall</strong><p class="muted">'+fmt(r.positive)+' of '+fmt(r.tested)+' moves looked cheaper in isolation. The highest-ranked move followed product '+fmt(r.top)+'.</p>';
    const counts=Array(32).fill(0);
    const bin=rank=>Math.max(0,Math.floor((rank-1)/128));
    for(const k of r.ranks)counts[bin(k)]++;
    const peak=Math.max(...counts);
    const buttons=$("#clockChart .clockRanks");
    const info=i=>fmt(i*128+1)+"–"+fmt((i+1)*128)+" · "+fmt(counts[i])+" selected";
    buttons.innerHTML=counts.map((n,i)=>'<button type="button" aria-label="Products '+info(i)+'" title="'+info(i)+'" data-pos="'+i+'"><i style="height:'+(100*n/peak)+'%"></i></button>').join("");
    let at;
    const show=i=>{
        at=(i+counts.length)%counts.length;
        $("#clockInspect").textContent=info(at);
        for(const b of buttons.children)b.setAttribute("aria-pressed",Number(b.dataset.pos)===at?"true":"false");
    };
    for(const b of buttons.children)b.onclick=()=>show(Number(b.dataset.pos));
    $("#clockPrev").onclick=()=>show(at-1);
    $("#clockNext").onclick=()=>show(at+1);
    show(bin(r.top));
    $("#clockNote").textContent=label+" "+inputs;
 }else{
    $("#clockModel").innerHTML='<strong>Two independent calculations</strong>'+stat("Rust search states",fmt(r.states))+stat("Transitions",fmt(r.transitions))+stat("Peak pending terms",fmt(r.depth));
    if(r.crossing){
        const c=r.crossing;
        $("#clockNote").textContent="Moving the addition for C["+Math.floor(c.output/16)+", "+(c.output%16)+"] past the next copy is equivalent to moving that copy earlier. The copy test rules out a cheaper program. Indices start at zero.";
        proof.onclick=()=>{
            const i=model.controls.tight.findIndex(t=>t.proof===c.proof);
            if(i<0)return;
            $("#exactCase").value=String(i);
            $("#exactVariant").value="lrat";
            exactStudy();
            if(location.hash==="#evidence/exactStudy")$("#exactStudy").scrollIntoView();
            else location.hash="evidence/exactStudy";
        };
    }else{
        $("#clockNote").textContent=label+" "+inputs+" A reverse calculation confirmed the complete reduction bound."+
          (r.best<r.score?" The saving came from rearranging storage and input copies. The arithmetic stayed in place.":"");
    }
 }
}
function comparisons(){
 priorityStudy();
 walkStudies();
 parentStudy();
 exactStudy();
 transferStudy();
 conflictStudy();
 slotStudy();
 placementGrid();
 coverageStudy();
 displacementStudy();
 movementStudy();
 clockStudy();
 placementStudy();
 timingStudy();
 policies();
 focusStudy();
 sweeps();
 const {panels,runs,example,trials,independent,series=[],routes=[]}=model.controls;
 const jump=x=>link(x.sha,fmt(x.score));
 const witness=model.controls.witness;
 $("#witness").hidden=!witness;
 if(witness){
    $("#witnessTable").innerHTML='<div class="compare"><b>Step</b><b>Product¹</b><b>Output²</b><b>Cost</b>'+
      '<span>Start</span><span>—</span><span>—</span>'+link(witness.parent,fmt(witness.start))+
      witness.chain.map((s,i)=>'<span class="'+(s.gain?"good":"")+'">'+(s.gain?"Improved":"Edit "+(i+1))+'</span><span>'+fmt(s.product)+'</span><span>'+s.output+'</span>'+jump(s)).join("")+
      '</div><p class="muted">¹ Instruction number in the starting program. ² Output index, starting at zero.</p>';
 }
 const proofs=model.proofs||[];
 $("#proofs").hidden=proofs.length===0;
 if(proofs.length){
    const hits=proofs.filter(p=>p.score===p.lower);
    const list=proofs.slice(0,6);
    $("#proofTable").innerHTML='<div class="compare"><b>Program</b><b>Bound</b><b>Gap</b><b>Proof</b>'+
      list.map(p=>jump(p)+'<span>'+fmt(p.lower)+'</span><span class="'+(p.lower===p.score?"good":"")+'">'+fmt(p.score-p.lower)+'</span><a download href="/proof/'+p.sha+'.json" aria-label="Download allocation certificate for '+p.score+'">'+scopeName(p)+' ↓</a>').join("")+'</div>';
    $("#proofNote").textContent=fmt(hits.length)+" of "+fmt(proofs.length)+" bounds match the program cost. "+fmt(hits.filter(p=>p.regrouping).length)+" also cover all regroupings. Showing the "+fmt(list.length)+" lowest costs with certificates.";
 }
 $("#case").hidden=Object.keys(example).length!==7;
 if(!$("#case").hidden){
  const cost=k=>jump(example[k]);
  $("#casePath").innerHTML='<div class="branch"><small>Shared parent</small>'+cost("f13c9cc1")+'</div>'+
    '<div class="fork"><div class="branch"><small>First branch</small>'+cost("5ab0aee8")+'<i>↓</i><small>Repaired</small>'+cost("4af86824")+'</div>'+
    '<div class="branch"><small>Second branch</small>'+cost("2ab98665")+'<i>↓</i><small>Repaired</small><span>'+cost("1f0a3492")+' → '+cost("dc5f8b8c")+'</span></div></div>'+
    '<div class="branch result"><small>Five sections joined</small>'+cost("1865fd77")+'</div>';
 }
 $("#thresholds").hidden=trials.length===0;
 if(trials.length){
  const arms=["strict","neutral","uphill"];
  $("#thresholdTable").innerHTML='<div class="compare"><b>First pass</b><b>Runs</b><b>Mean</b><b>Best</b>'+
    arms.map(a=>{
       const items=trials.filter(x=>x.arm===a).sort((a,b)=>a.score-b.score);
       return '<span>'+title(a)+'</span><span>'+items.length+'</span><span>'+(items.length?(sum(items,"score")/items.length).toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2}):"—")+'</span>'+(items.length?jump(items[0]):'<span>—</span>');
    }).join("")+'</div>';
 }
 $("#cold").hidden=!independent;
 if(independent){
  $("#coldDetails").innerHTML='<div class="minor">Initial cost'+link(independent.root,fmt(independent.start))+'</div>'+
      '<div class="minor">Best after '+fmt(independent.depth)+' steps'+jump(independent)+'</div>'+
      '<div class="minor">Change from start<b class="good">'+amount(independent.score-independent.start)+'</b></div>';
 }
 const names=["original 8+8","alternate 8+8","7+9"];
 $("#refinement").hidden=series.length!==3;
 if(series.length===3){
   $("#refinementTable").innerHTML='<div class="compare"><b>Panel</b><b>R1</b><b>R2</b><b>R3</b>'+
   series.map((line,i)=>'<span>'+title(names[i])+'</span>'+line.map(jump).join("")).join("")+'</div>';
 }
 $("#routes").hidden=routes.length===0;
 if(routes.length)$("#routeTable").innerHTML=routes.map((r,i)=>'<div class="minor"><span>'+esc(r.label)+'</span><span>'+jump(r)+(i?' <span class="quiet">('+amount(r.score-routes[0].score)+')</span>':'')+'</span></div>').join("");
 const branches=names.map(n=>panels.filter(p=>p.note.includes("the "+n+" panel")));
 const steps=Math.min(...branches.map(b=>b.length));
 $("#comparison").hidden=steps<5;
 if(steps>=5){
  const extra=steps>5;
  $("#panelTable").innerHTML='<div class="compare"><b>Panel</b><b>Start</b><b>Pass 5</b>'+(extra?'<b>Pass '+steps+'</b>':'<b>Δ</b>')+
    branches.map((b,i)=>'<span>'+title(names[i])+'</span>'+link(b[0].parent,fmt(b[0].prior))+link(b[4].child,fmt(b[4].score))+
        (extra?link(b[steps-1].child,fmt(b[steps-1].score)):'<span class="good">'+amount(b[4].score-b[0].prior)+'</span>')).join("")+'</div>';
  $("#panelCaption").textContent=extra?"The last column includes wider follow-up passes completed on all three branches.":"Click any cost to see that program.";
 }
 const seeds=[...new Set(runs.map(r=>r.seed))].filter(s=>new Set(runs.filter(r=>r.seed===s).map(r=>r.arm)).size===2);
 $("#paired").hidden=seeds.length===0;
 if(seeds.length){
  const pair=(s,a)=>runs.find(x=>x.seed===s&&x.arm===a);
  $("#pairs").innerHTML='<div class="compare pairs"><b>Seed</b><b>Direct</b><b>After rewrite</b><b>Δ</b>'+
   seeds.map(s=>{const a=pair(s,"direct"),b=pair(s,"neutral");return '<span>'+s+'</span>'+link(a.sha,fmt(a.score))+link(b.sha,fmt(b.score))+
     '<span class="good">'+amount(b.score-a.score)+'</span>';}).join("")+'</div>';
 }
}
function activeRuns(d){
 const verified=[...(d.checking||[])];
 const queue=d.controls?.swaps?.window_search;
 if(queue?.active&&queue.width===4)verified.unshift({...queue,kind:"four"});
 $("#verificationLive").hidden=!verified.length;
 $("#checkingRows").innerHTML=verified.map(r=>{
   const batch=({windows:"Independent integer replay",pricing:r.total===69529?"Five-instruction orders":"Storage price search",four:"Four-instruction orders",rotations:"Three-instruction rotations",swaps:"Two-instruction swaps",insertions:"Product timing groups",branches:"Separate cases"})[r.kind];
   const name=batch??({calendar:"Arithmetic order comparisons",shuffle:"Multiple reads per input",singles:"Product timing",forward:"Forward verification",reverse:"Backward verification",refresh:"Update input prices",demand:"Backward timing check","full-dates":"All dates · forward check",compressed:"Forward timing check"})[r.kind];
   const label=r.kind==="windows"?"Verifying storage prices for each order":r.kind==="pricing"?"Testing changes to the arithmetic order":r.kind==="four"?'<a href="#evidence/orders">'+fmt(r.done-r.priced)+' unresolved on the first pass →</a>':batch?(r.kind==="branches"?"Splitting fractional choices":"Checking nearby storage assignments"):({calendar:"Input and output schedules priced",shuffle:"Testing different read times with unrestricted copies",singles:fmt(r.done*240)+" one-read moves priced"})[r.kind]??(r.radius!==undefined?(r.radius===16?"All 16 reads may move":"Up to "+r.radius+" moved reads per input"):fmt(r.done*27000)+(r.kind==="refresh"?" pairs processed":" pairs checked"));
   const total=r.total||512;
   const complete=fmt(r.done)+' / '+fmt(total)+(batch?" trials":r.kind==="calendar"?" schedules":" inputs");
   const ratio=(100*r.done/total).toFixed(2);
   return '<div class="checkRow"><div class="row"><span>'+esc(name)+' · '+link(r.sha,fmt(r.score))+'</span><b>'+complete+'</b></div><div class="checkTrack" role="progressbar" aria-label="'+esc(name)+'" aria-valuenow="'+r.done+'" aria-valuemin="0" aria-valuemax="'+total+'"><i style="width:'+ratio+'%"></i></div><div class="row muted"><span>'+label+'</span><span>'+fmt(Math.floor((d.now-r.started)/60))+' min elapsed</span></div></div>';
 }).join("");
 const jobs=d.inflight||[];
 $("#pricingLive").hidden=!jobs.length;
 if(!jobs.length)return;
 $("#activeCount").textContent=fmt(jobs.length)+" running";
 $("#moveCount").textContent=fmt(sum(jobs,"moves"))+" choices · "+fmt(sum(jobs,"cuts"))+" capacity checks";
 const names={mixed_arithmetic:"Reorder arithmetic slots",many_pair:"Move pairs and all inputs",many_product:"Move products and all inputs",permutations:"Exchange product slots",site_relay:"Copies and sum transfers",site_fork:"Copy slots and input pairs",sum_relay:"Sums and transfers",product_relay:"Products and transfers",pair_relay:"Pairs and transfers",fork_relay:"Two input copies",many_relay:"Any number of input copies",input_relay:"Moving inputs",product_motion:"Product timing",sum_motion:"Addition timing",selected:"Selected slots",before:"Before products",after:"After products",around:"Either side",mid:"Between products",slide:"Shift copies",left:"Earlier copies",right:"Later copies",tree:"Input trees",route:"Input routing",sum:"Addition trees",tier:"Tier assignment",relay:"Transfers between tiers",relays:"Transfers between tiers",block:"Whole reductions",blocks:"Whole reductions"};
 $("#activeRuns").innerHTML=jobs.map(r=>{
  const sec=Math.floor(d.now-r.started);
  const elapsed=sec<60?sec+"s":Math.floor(sec/60)+"m "+sec%60+"s";
  const updated=r.last_update?'<small>Last change '+Math.floor((d.now-r.last_update)/60)+'m ago</small>':'';
  return '<div class="runningTest"><span>'+link(r.sha,fmt(r.score))+' · '+esc(names[r.kind]||"Allocation")+'</span><span>'+(r.phase==="integer"?"Integer repair":"Round "+fmt(r.round))+updated+'</span><span>'+fmt(r.moves)+' choices</span><span>'+fmt(r.cuts)+' checks</span><span>'+elapsed+'</span></div>';
 }).join("");
}
function tieView(t){
 const panel=$("#ties");
 if(!panel)return;
 panel.hidden=!t||t.total<2;
 if(panel.hidden)return;
 const [low,high]=t.ranges.copies;
 $("#tieHeadline").textContent=fmt(t.total)+" programs at "+fmt(t.score);
 $("#tieSpan").textContent=fmt(low.copies)+(low.copies===high.copies?"":"–"+fmt(high.copies))+" copies";
 if(!panel.open)return;
 const limits=model.copy_limits||[];
 const box=$("#copyLimits");
 box.hidden=!limits.length;
 const version=limits.map(r=>r.proof+(r.achieved||"")).join(",");
 if(limits.length&&box.dataset.version!==version){
  box.dataset.version=version;
  $("#copyLimitRows").innerHTML=limits.map(r=>{
    const n=r.minimum_copies_at_score;
    const label=r.achieved===r.sha?"Minimum reached":r.achieved?link(r.achieved,"Saved "+fmt(r.copies-n)):"Lower bound";
    return '<div class="copyLimit">'+link(r.sha,r.sha.slice(0,8))+'<span>'+fmt(r.copies)+' → <b>'+fmt(n)+'</b></span><span>'+label+'</span><a href="/compact/'+r.proof+'.json" download>Proof ↓</a></div>';
  }).join("");
 }
 const width=Math.ceil((high.copies-low.copies+1)/36);
 const buckets=Array(Math.ceil((high.copies-low.copies+1)/width)).fill(0);
 for(const [copies,n] of t.by_count)buckets[Math.floor((copies-low.copies)/width)]+=n;
 const peak=Math.max(...buckets);
 $("#copyHist").innerHTML=buckets.map((n,i)=>{
   const a=low.copies+i*width, b=Math.min(high.copies,a+width-1);
   return '<i style="height:'+(n?Math.max(4,n*100/peak):0)+'%" title="'+fmt(a)+(a===b?"":"–"+fmt(b))+' copies · '+fmt(n)+' programs"></i>';
 }).join("");
 const index=buckets.indexOf(peak),lo=low.copies+width*index,hi=Math.min(high.copies,lo+width-1);
 const popular=fmt(peak)+" at "+fmt(lo)+(lo===hi?"":"–"+fmt(hi));
 $("#copyScale").innerHTML="<span>"+fmt(low.copies)+"</span><strong>"+popular+"</strong><span>"+fmt(high.copies)+"</span>";
 $("#copyHist").setAttribute("aria-label","Programs by copy count. Largest group has "+popular+" copies.");
 const m=$("#tieMetric").value,range=t.ranges[m];
 const key=t.score+"-"+m+"-"+range.map(p=>p.sha).join("-");
 if($("#tieCompare").dataset.key===key)return;
 $("#tieCompare").dataset.key=key;
 $("#tieCompare").innerHTML=range.map((r,i)=>'<div><span>'+(i?"Most":"Least")+'</span><strong>'+fmt(r[m])+'</strong>'+link(r.sha,r.sha.slice(0,8))+'<a href="#path/'+r.sha+'">Path →</a></div>').join("");
}
if($("#ties")){
 $("#ties").ontoggle=$("#tieMetric").onchange=()=>tieView(model?.ties);
}
function render(){
 tieView(model.ties);
 activeRuns(model);
 layoutView.update(model);
 matrixView.update(model);
 pathView.update(model);
 const d=model,b=d.best,ref=d.refs.find(x=>x.score===63026),seed=d.seed;
 const total=sum(d.stats,"total"),valid=total-sum(d.stats,"rejected"),unique=valid-sum(d.stats,"duplicates");
 const saved=seed.score-b.score;
 const speed=d.speed;
 $("#rustLive").hidden=!speed?.total;
 $("#throughput").hidden=!speed?.samples?.length;
 if(speed) {
   const minutes=speed.minutes||[],peak=Math.max(1,...minutes.map(x=>x[0]));
   const bars=minutes.map(([total,fresh],i)=>'<i title="'+(10-i)+' min ago · '+fmt(total)+' verified · '+fmt(fresh)+' new" style="height:'+Math.max(3,100*total/peak)+'%"><em style="height:'+(100*fresh/Math.max(1,total))+'%"></em></i>').join("");
   $("#rustLive").innerHTML='<b>Rust</b><span>'+fmt(speed.last_minute)+' verified · '+fmt(speed.new_minute)+' new in 60s</span><span class="activityBars" aria-label="Verified and new trials per minute over ten minutes">'+bars+'</span><span>'+fmt(speed.total)+' total · '+fmt(speed.distinct_programs)+' unique</span><a href="#evidence">Compare speeds →</a>';
   const duration=t=>t<1?(1000*t).toFixed(t<.01?2:1)+" ms":t.toFixed(2)+" s";
   $("#timingTable").innerHTML='<div class="compare"><b>Workload</b><b>Python</b><b>Rust</b><b>Speedup</b>'+
     speed.samples.map(([job,a,b])=>'<span>'+esc(job)+'</span><span>'+duration(a)+'</span><span>'+duration(b)+'</span><strong class="good">'+(a/b).toFixed(2)+'×</strong>').join("")+'</div>';
 }
 const swap=speed?.twist;
 $("#twistBench").hidden=!swap;
 if(swap && !$("#twistCompare").hasChildNodes()){
   const pick=$("#twistPick");
   $("#twistInfo").innerHTML="For the "+link(swap.input,fmt(61565))+" schedule, each input has 16 reads with 15 alternative times per read. The new Rust code shares work between copy schedules and skips options that cannot improve the cost.";
   pick.onchange=()=>{
     const rate=pick.value==="rate",cpu=pick.value==="cpu";
     const time=r=>cpu?r.user_s+r.system_s:r.elapsed_s;
     const totals=[0,0];
     const values=swap.runs.map(r=>{
       const seconds=time(r);
       totals[Number(r.build==="optimized")]+=seconds;
       return rate?swap.raw_changes/seconds:seconds;
     });
     const max=Math.max(...values);
     const bars=values.map((v,i)=>{
       const fast=swap.runs[i].build==="optimized";
       return '<div class="pricingBar'+(fast?' optimized':'')+'"><span>'+(i+1)+' · '+(fast?'Updated':'Original')+'</span><meter min="0" max="'+max+'" value="'+v+'" aria-label="Run '+(i+1)+'"></meter><b>'+(rate?fmt(Math.round(v))+'/s':v.toFixed(2)+' s')+'</b></div>';
     });
     $("#twistCompare").innerHTML=bars.join("");
     const ratio=totals[0]/totals[1];
     const value=v=>rate?fmt(Math.round(2*swap.raw_changes/v))+" moves/s":v.toFixed(2)+" s";
     $("#twistCopy").textContent=(rate?"Combined rate":"Total "+(cpu?"CPU":"elapsed")+" time")+" across both runs went from "+value(totals[0])+" to "+value(totals[1])+". This gives "+ratio.toFixed(2)+"× the "+(cpu?"work per CPU second.":"throughput.");
   };
   pick.onchange();
 }
 const bench=speed?.native;
 $("#nativeBench").hidden=!bench;
 if(bench && !$("#nativePick").hasChildNodes()){
   const pick=$("#nativePick");
   pick.innerHTML='<option value="-1">All trials</option>'+bench.cases.map((v,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(labels["rust_"+v.arm]||v.arm)+'</option>').join("");
   $("#nativeInfo").textContent="The same 12 searches ran four times each in rotated order on this server. Each build returned the same programs and search counts. Times are totals while other experiments were running.";
   pick.onchange=()=>{
     const i=Number(pick.value),r=i<0?bench.totals:bench.cases[i];
     const seconds=t=>t.toFixed(2)+" s";
     $("#nativeTable").innerHTML='<div class="compare"><b>Rust build</b><b>Search</b><b>Checked</b><b>Ratio</b>'+
       bench.builds.map((name,j)=>'<span>'+esc(name)+'</span><span>'+seconds(r.native[j])+'</span><span>'+seconds(r.checked[j])+'</span><strong>'+(r.native[0]/r.native[j]).toFixed(2)+'×</strong>').join("")+'</div>';
     $("#nativeNote").textContent=(i<0?fmt(bench.trials)+" trials per build. ":"Seed "+r.seed+" · "+fmt(r.cost)+" → "+fmt(r.score)+" · "+bench.repeat+" runs. ")+"The second build targets this CPU. The third also skips impossible placements earlier. Ratios compare search time with the original build. Checked includes both external checks. A separate comparison across "+fmt(bench.checks.total)+" windows matched all "+fmt(bench.checks.patches)+" rebuilt programs.";
   };
   pick.onchange();
 }
 const timing=speed?.scaling;
 $("#scaling").hidden=!timing;
 if(timing && !$("#scaleTable").hasChildNodes()){
   const {past:a,stream:s,conflicts,batch,width,rent}=timing;
   const gib=n=>(n/1048576).toFixed(2)+" GiB";
   const minutes=n=>(n/60).toFixed(2)+" min";
   const names=[["Time","seconds",minutes],["Peak RAM","rss_kib",gib],["Clauses","clauses",n=>fmt(Math.round(n/1e6))+" M"],["Capped","capped",fmt]];
   $("#scaleTable").innerHTML='<p>Both Rust versions tested '+fmt(a.trials)+' windows of '+fmt(width)+' instructions on the same '+fmt(timing.score)+' program. Each window allowed '+fmt(rent)+' additional values to change storage.</p>'+
     '<div class="compare"><b>Measure</b><b>Original</b><b>Incremental</b><b>Ratio</b>'+
     names.map(([name,field,show])=>'<span>'+name+'</span><span>'+show(a[field])+'</span><span>'+show(s[field])+'</span><strong>'+(a[field]/s[field]).toFixed(2)+'×</strong>').join("")+'</div>'+
     '<p class="muted">The new solver updates storage limits as values enter or leave. Times sum '+fmt(a.times.length)+' batches of '+fmt(batch)+' windows, each with a limit of '+fmt(conflicts)+' conflicts per window. Peak memory is the maximum across batches. Capped windows remain unresolved. Neither search found a cheaper program.</p>';
 }
 $("#stamp").textContent=new Date(d.now*1000).toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"})+"  ·  "+stamp(d.now)+" UTC";
 $("#best").textContent=fmt(b.score);
 $("#savings").innerHTML=(ref?'<div class="row"><span>vs. public '+fmt(ref.score)+'</span><b class="good">↓ '+fmt(ref.score-b.score)+' ('+((1-b.score/ref.score)*100).toFixed(2)+'%)</b></div>':'')+
 '<div class="row"><span>vs. seed '+fmt(seed.score)+'</span><b class="'+(saved?"good":"")+'">'+(saved?"↓ "+fmt(saved):"Tied")+'</b></div>';
 $("#download").href="/ir/"+b.sha+".ir";
 $("#metrics").innerHTML=[["Verified trials",valid],["Unique new programs",unique],["Improved parent",sum(d.stats,"better")],["Record improvements",sum(d.stats,"records")]].map(([k,v])=>'<div><span>'+k+'</span><strong>'+fmt(v)+'</strong></div>').join("");
 const lanes=new Map(d.lanes.map(l=>[l.lane,l]));
 for(const r of d.stats)if(!lanes.has(r.lane))lanes.set(r.lane,{lane:r.lane,status:"complete",note:"Verified evaluations"});
 let ordered=[...lanes.values()].sort((a,b)=>(b.status==="active")-(a.status==="active")||(b.seq||0)-(a.seq||0));
 $("#directionNote").textContent=fmt(sum(d.stats,"rejected"))+" rejected · "+fmt(sum(d.stats,"duplicates"))+" duplicates";
 const active=ordered.filter(r=>r.status==="active").length;
 const count=Math.max(4,active);
 $("#moreLanes").hidden=ordered.length<=count;
 $("#moreLanes").setAttribute("aria-expanded",String(showAllLanes));
 $("#moreLanes").textContent=showAllLanes?"Show fewer directions":"Show all "+ordered.length+" directions";
 $("#restored").hidden=!d.restored;
 if(d.restored)$("#restored").textContent="Restored from "+fmt(d.restored.restored_programs)+" of "+fmt(d.restored.original_programs)+" saved programs. Counts include only restored and subsequent evaluations.";
 $("#lanes").innerHTML=ordered.slice(0,showAllLanes?ordered.length:count).map(r=>{
  const st=d.stats.find(z=>z.lane===r.lane)||{};
  return '<button class="lane" data-lane="'+esc(r.lane)+'"><div class="row"><h3>'+label(r.lane)+'</h3>'+status(r.status,title(r.status))+'</div><p title="'+esc(r.note)+'">'+esc(r.note)+'</p><div class="row nums"><span>Trials <b>'+fmt(st.total||0)+'</b></span><span>Best <b>'+fmt(st.best)+'</b></span></div></button>';
 }).join("");
 const opts=$("#byLane");
 for(const lane of lanes.keys())if(![...opts.options].some(o=>o.value===lane))opts.add(new Option(labels[lane]||lane,lane));
 $("#latest").innerHTML=table(d.rows.slice(0,6));
 historyTable();
 $("#notes").innerHTML=d.briefs.map(n=>'<div class="log"><div class="muted">'+stamp(n.ts)+' UTC · '+label(n.lane)+' · '+title(n.status)+'</div>'+esc(n.note)+'</div>').join("");
 $("#costs").innerHTML=formatCosts(b);
 comparisons();
 evidenceMenu();
 $("#refs").innerHTML=[seed,...d.refs].map(p=>'<div class="minor">'+link(p.sha,fmt(p.score)+" ↗")+'<span>'+esc(p===seed?"Starting program":p.note.replace("server-sm120 · ",""))+'</span></div>').join("");
 $("#foot").textContent="Last evaluation "+(d.rows.length?stamp(d.rows[0].ts)+" UTC":"pending");
 redraw();
}
function redraw(){
 if(!model||$("#overview").hidden)return;
 const canvas=$("#chart"),w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
 const scale=Math.min(3,window.devicePixelRatio||1);
 canvas.width=w*scale;canvas.height=h*scale;
 const c=canvas.getContext("2d");c.scale(scale,scale);
 const styles=getComputedStyle(canvas);
 const color=name=>styles.getPropertyValue("--"+name).trim();
 const grid=color("grid"),axis=color("axis"),bestLine=color("blue"),trial=color("trial"),duplicate=color("duplicate");
 const left=49,right=w-12,top=16,bottom=h-23;
 const data=model.points, n=data.at(-1)?.[0]||0;
 const records=data.filter(r=>r[4]==="record");
 const start=mode==="last"?Math.max(0,n-100):mode==="recent"?(records.at(-13)?.[0]||0):0;
 const base=model.seed.score,best=model.best.score;
 const sample=data.filter(r=>r[0]>start&&r[3]!=null);
 let v=base;points=[];
 for(const a of data)if(a[0]<=start&&a[3]!=null)v=Math.min(v,a[3]);
 const max=mode==="recent"?v+1:mode==="near"?Math.max(base+6,best+28):Math.max(...sample.map(r=>r[3]),v,best+10);
 const min=best-Math.max(2,(max-best)*.12);
 const tick=Math.pow(10,Math.floor(Math.log10((max-min)/4)));
 const step=[1,2,2.5,5,10].map(i=>Math.max(1,Math.round(tick*i))).find(x=>x>=(max-min)/5)||Math.ceil((max-min)/4);
 const lo=Math.floor(min/step)*step,hi=Math.ceil(max/step)*step;
 const t0=start?(data.find(r=>r[0]===start)?.[1]||model.seed.ts):model.seed.ts;
 const end=Math.max(data.at(-1)?.[1]||t0,t0+1),begin=byTime?t0:start,span=byTime?end-t0:Math.max(1,n-start);
 const X=i=>left+(i-begin)/span*(right-left);
 const Y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
 c.font="11px Arial";c.lineWidth=1;c.textAlign="right";
 for(let v=lo;v<=hi;v+=step){
  const y=Math.round(Y(v))+.5;c.strokeStyle=grid;c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();
  c.fillStyle=axis;c.fillText(fmt(v),left-8,y+3);
 }
 const ticks=Math.min(w<360?2:w<560?3:6,n-start);
 for(let i=0;i<=ticks;i++){
   let k=begin+span*i/Math.max(1,ticks);if(!byTime)k=Math.round(k);
   c.textAlign=i===ticks?"right":i?"center":"left";c.fillStyle=axis;c.fillText(byTime?stamp(k).slice(0,span>900?5:8):fmt(k),X(k),bottom+18);
 }
 const path=new Path2D();path.moveTo(left,Y(v));
 for(const r of sample){
   const x=X(r[byTime?1:0]);
   if(r[3]<=hi){
     const y=Y(r[3]);points.push({x,y,r});
     c.beginPath();c.fillStyle=r[4]==="record"?bestLine:r[4]==="duplicate"?duplicate:trial;
     c.arc(x,y,r[4]==="record"?3.6:2.2,0,Math.PI*2);c.fill();
   }
   if(r[3]<v){path.lineTo(x,Y(v));v=r[3];path.lineTo(x,Y(v));}
 }
 path.lineTo(right,Y(v));
 c.strokeStyle=bestLine;c.lineWidth=2.4;c.stroke(path);
 path.lineTo(right,bottom);path.lineTo(left,bottom);path.closePath();c.fillStyle=color("area");c.fill(path);
 c.beginPath();c.arc(right,Y(v),4,0,Math.PI*2);c.fillStyle=bestLine;c.fill();
 const scope=mode==="recent"?"Last "+Math.min(12,records.length)+" records":fmt(n-start)+" trials";
 $("#axis").textContent=scope+(model.step>1 && mode!=="last"?" · sampled":"");
 $("#toggleAxis").textContent=(byTime?"Time (UTC)":"Trial #")+" ⇄";
 canvas.setAttribute("aria-label","Cost by "+(byTime?"time in UTC":"trial")+". Best cost "+fmt(best)+" after "+fmt(n)+" trials.");
}
$("#moreLanes").onclick=()=>{showAllLanes=!showAllLanes;render();if(!showAllLanes)$("#lanes").scrollIntoView({block:"center"});};
$("#toggleAxis").onclick=()=>{byTime=!byTime;redraw();};
function nearest(e){
 const box=$("#chart").getBoundingClientRect();
 const x=e.clientX-box.left,y=e.clientY-box.top;
 let near=null,dist=20;
 for(const p of points){const d=Math.hypot(p.x-x,p.y-y);if(d<=dist){dist=d;near=p}}
 return near;
}
$("#chart").onpointermove=e=>{
 const p=nearest(e),tip=$("#tip");
 tip.hidden=!p;
 if(!p)return;
 tip.innerHTML="<b>"+fmt(p.r[3])+"</b><br>Trial "+fmt(p.r[0])+" · "+label(p.r[2])+"<br>"+title(p.r[4])+" · "+stamp(p.r[1])+" UTC";
 tip.style.left=Math.max(0,Math.min(p.x+12,$("#chart").clientWidth-tip.offsetWidth))+"px";
 tip.style.top=Math.max(0,p.y-tip.offsetHeight-9)+"px";
};
$("#chart").onpointerleave=()=>$("#tip").hidden=true;
$("#chart").onclick=e=>{const p=nearest(e);if(p)inspect(p.r[5]);};
async function inspect(key){
 const detail=$("#detail"),dialog=$("#drawer");
 focusKey=key;
 if(!dialog.open)dialog.showModal();
 detail.textContent="Loading program…";
 try{
  const req=await fetch("/api/node/"+key);
  if(!req.ok)throw Error();
  const p=await req.json();
  if(focusKey!==key)return;
  detail.innerHTML='<h2>'+fmt(p.score)+'</h2><div class="subline">Weighted reads · '+label(p.lane)+' · '+stamp(p.ts)+' UTC</div><p>'+esc(p.note)+'</p><div class="actions"><a class="primary" href="/ir/'+p.sha+'.ir" download>Download IR ↓</a><button class="outline" id="copy">Copy SHA-256</button></div><code>'+p.sha+'</code><h3>Verified read costs</h3>'+formatCosts(p)+'<div class="minor">Highest memory address<b>'+fmt(p.peak)+'</b></div><h3>Lineage · '+fmt(p.depth)+' steps</h3>'+
   p.path.map((x,i)=>'<div class="minor" title="'+esc(x.note)+'"><span>'+(i?link(x.sha,fmt(x.score)):fmt(x.score))+' · '+label(x.lane)+'</span><span class="quiet">'+(i===p.path.length-1?"Root":x.score===p.path[i+1].score?"Equal cost":amount(x.score-p.path[i+1].score))+'</span></div>').join("")+
   (p.fusion?'<h3>Sources of stored values</h3><p>Each value includes a storage tier and its readers. Shared choices count toward the first matching program.</p>'+
    p.fusion.sources.map(x=>'<div class="minor"><span>'+link(x.sha,fmt(x.score))+' · '+label(x.lane)+'</span><span class="quiet">'+fmt(x.count)+' values</span></div>').join("")+
    (p.fusion.new?'<div class="minor">New choices<b>'+fmt(p.fusion.new)+'</b></div>':""):"")+
   (p.donors.length?'<h3>Sections from other programs</h3>'+p.donors.map(x=>'<div class="minor"><span>'+link(x.sha,fmt(x.score))+' · '+label(x.lane)+'</span><span class="quiet">'+fmt(x.ops)+' operations</span></div>').join(""):"")+
   (p.components?.length?'<h3>Input copies and output sums</h3>'+p.components.map(x=>'<div class="minor"><span>'+link(x.sha,fmt(x.score))+' · '+label(x.lane)+'</span><span class="quiet">'+fmt(x.inputs)+' inputs · '+fmt(x.outputs)+' sums</span></div>').join(""):"")+
   (p.children.length?'<h3>Direct descendants</h3>'+p.children.map(x=>'<div class="minor"><span>'+link(x.sha,fmt(x.score))+' · '+label(x.lane)+'</span><span class="quiet">'+amount(x.score-p.score)+'</span></div>').join(""):"");
  const where=$("#detail code");
  if(p.copy_limit){
    const c=p.copy_limit;
    const n=fmt(c.minimum_copies_at_score);
    const text=c.achieved===p.sha?"This program already reaches that count.":c.achieved?"The "+link(c.achieved,"shorter program")+" reaches that count at the same score.":"Finding a program at the bound is still open.";
    where.insertAdjacentHTML("afterend",'<div class="minor" id="compactBound"><span>Copy count ≥ '+n+'</span><a href="/compact/'+c.proof+'.json" download>Proof ↓</a></div><p class="muted">Fix the arithmetic and partial-sum transfers. Allow changes of tier, deletion of input copies and changes of input supplier. At '+fmt(p.score)+' weighted reads, at least '+n+' copies remain. '+text+'</p>');
  }
  if(p.proof){
    const proof=p.proof;
    if(proof.relays){
        const scope = proof.relays==="raw" ? "input values" : proof.relays==="sums" ? "partial sums" : "partial sums and input values";
        const selected = proof.relay_owners ? " for "+fmt(proof.relay_owners)+" selected coordinates" : "";
        where.insertAdjacentHTML("afterend",'<p class="muted">Between operations, '+scope+" may change tiers"+selected+". "+(proof.inputs?"All input copies can change suppliers or be deleted. ":"")+(proof.sites?fmt(proof.sites)+" extra input copy times are available. ":"")+(proof.input_paths?"Every input can instead follow a single path at arbitrary times. ":"")+(proof.unlimited?fmt(proof.forks)+" inputs allow arbitrary copy times and counts within capacity. ":proof.forks?fmt(proof.forks)+" inputs can maintain two simultaneous copies at arbitrary times. ":"")+"Each output may regroup additions. The arithmetic order stays fixed.</p>");
    }
    if(proof.routing && !proof.relays){const txt=proof.routing==="Sites"?"Copies can be deleted or placed at any of "+fmt(proof.sites)+" extra slots listed in this certificate. Each slot fixes a specific input and time. All reads of each input may change suppliers.":proof.routing==="Products"?"Multiplications can select any earlier copy. The copy operations keep their original sources.":proof.routing==="Relink"?"Multiplications and copies can select any earlier instance of the same input.":"Copies can also be deleted. Both copies and multiplications can change sources.";where.insertAdjacentHTML("afterend",'<p class="muted">Input reassignment applies to '+fmt(proof.inputs)+' inputs. '+txt+' Product order, addition slots and output coordinates stay fixed.</p>');}
    where.insertAdjacentHTML("afterend",'<div class="minor">'+(proof.relays?"Bound including transfers":proof.routing?"Bound including input changes":proof.regrouping?"Bound including regrouped sums":"Fixed-trace bound")+'<b>'+fmt(proof.lower)+'</b></div><div class="minor"><span>'+(proof.lower===p.score?(proof.routing?"Optimal within this scope":proof.regrouping?"Optimal addresses and sum grouping":"Optimal address allocation"):"Open gap of "+fmt(p.score-proof.lower))+'</span><a href="/proof/'+p.sha+'.json" download>Certificate ↓</a></div>');
  }
  const share=document.createElement("a");
  share.href="#program/"+p.sha;
  share.className="outline";
  share.textContent="Link ↗";
  share.title="Permanent link to this program";
  share.target="_blank";
  share.rel="noopener";
  $("#detail .actions").append(share);
  const trail=document.createElement("a");
  trail.href="#path/"+p.sha;trail.className="outline";trail.textContent="View path";
  trail.onclick=()=>dialog.close();
  $("#detail .actions").append(trail);
  if(model?.profiles){
    const map=document.createElement("a");
    map.href="#matrix/"+p.sha;map.className="outline";map.textContent="Cost map";
    map.onclick=()=>dialog.close();
    $("#detail .actions").append(map);
  }
  $("#copy").onclick=async e=>{
   const btn=e.currentTarget;
   try{await navigator.clipboard.writeText(p.sha);btn.textContent="Copied";}
   catch{const range=document.createRange();range.selectNodeContents($("#detail code"));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
    btn.textContent=document.execCommand("copy")?"Copied":"Hash selected";}
  };
  dialog.scrollTop=0;
 }catch{if(focusKey===key)detail.textContent="Could not load this program. Reopen to retry.";}
}
document.addEventListener("click",e=>{
 const open=e.target.closest("[data-open]"),lane=e.target.closest("[data-lane]"),range=e.target.closest("[data-mode]");
 if(open){inspect(open.dataset.open);return;}
 if(lane){$("#byLane").value=lane.dataset.lane;$("#byState").value="";$("#query").value="";page=1;location.hash="activity";}
 if(range){mode=range.dataset.mode;$$("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode));redraw();}
});
$("#close").onclick=()=>$("#drawer").close();
$("#drawer").onclose=()=>{
 focusKey="";
 if(location.hash.startsWith("#program/")) history.replaceState(null,"","#overview");
};
$("#drawer").onclick=e=>{if(e.clientX<e.currentTarget.getBoundingClientRect().left)e.currentTarget.close();};
$("#best").onclick=$("#inspect").onclick=()=>{if(model)inspect(model.best.sha);};
$("#seed").onclick=()=>{if(model)inspect(model.seed.sha);};
$("#byLane").onchange=$("#byState").onchange=filterChanged;
function message(word,cls){$("#state").textContent=word;$("#state").className=cls;}
async function refresh(){
 if(busy||paused||document.hidden)return;
 busy=true;
 try{
  const req=await fetch("/api/state",{cache:"no-store",signal:AbortSignal.timeout(9000)});
  if(!req.ok)throw Error();
  const d=await req.json();if(paused)return;
  model=d;
  render();
  message("Live data","ok");$("#error").hidden=true;
 }catch(e){
  if(!paused){message("Disconnected","bad");$("#error").textContent="Unable to refresh. "+(model?"Showing the last verified snapshot. ":"")+"Retrying automatically.";$("#error").hidden=false;}
 }finally{busy=false;}
}
$("#pause").onclick=()=>{
 paused=!paused;
 const txt=paused?"Resume live updates":"Pause live updates";
 $("#pause").setAttribute("aria-label",txt);$("#pause").title=txt;
 $("#pause path").setAttribute("d",paused?"M5 3l7 5-7 5z":"M5 3v10M11 3v10");
 if(paused)message("Paused","");else refresh();
};
window.addEventListener("hashchange",view);
document.addEventListener("visibilitychange",refresh);
new ResizeObserver(redraw).observe($("#graph"));
matrixView.bind();
layoutView.bind();
pathView.bind();
view();refresh();setInterval(refresh,4000);
