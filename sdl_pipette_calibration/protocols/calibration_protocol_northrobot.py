"""Hardware calibration protocol for the North Robotics SDL platform.

THIS FILE IS HARDWARE-SPECIFIC AND WILL NOT RUN ON OTHER SYSTEMS

This protocol is the production implementation used in the North Robotics lab.
It imports proprietary North Robot libraries (master_usdl_coordinator, Lash_E,
slack_agent) that are not part of this public repository and are not available
to external users.

It is included here as a reference example showing how a full hardware protocol
is structured. If you are adapting this framework to your own hardware, use
    protocols/calibration_protocol_template.py
as your starting point instead.

What this file demonstrates:
- How to initialize real hardware (robot + balance) in initialize()
- How to extract params from the optimizer and drive hardware in measure()
- How to handle vial swapping, tip conditioning, and mass-to-volume conversion
- How to set volume-dependent tip constraints in get_parameter_constraints()

Unified minimal interface:
    initialize(cfg) -> state (dict)
    measure(state, volume_mL, params, replicates) -> list[dict]
    wrapup(state) -> None

Per-replicate result keys:
    replicate, volume (mL), elapsed_s
Optional: start_time, end_time, echoed params.
"""
import time
import sys
import os
import yaml
import logging
import math
import random
import statistics
from numbers import Real
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from calibration_protocol_base import CalibrationProtocolBase

# Add utoronto_demo/ (three levels up: protocols/ -> sdl_pipette_calibration/ -> utoronto_demo/)
# to sys.path for North Robot imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from master_usdl_coordinator import Lash_E
from pipetting_data.pipetting_parameters import PipettingParameters

logger = logging.getLogger(__name__)

# Tip conditioning volume will be calculated dynamically based on target volumes

from pipetting_data.liquid_registry import get_liquid, load_liquids

LIQUIDS = load_liquids()

SCALE_SETTLE_MAX_SECONDS = 15.0
SCALE_SETTLE_CHECK_SECONDS = 2.0
# Air blown through a reused tip when the condition (volume or parameters) changes, so liquid
# left by the previous condition is not measured as part of the next one. Same as conditioning.
CONDITION_CHANGE_BLOWOUT_ML = 0.5


from pipetting_data.pipetting_parameters import PipettingParameters

class HardwareCalibrationProtocol(CalibrationProtocolBase):
    """Hardware calibration protocol implementing the abstract interface."""

    _workflow_binding = None

    def _report(self, message=""):
        if self._workflow_binding is None:
            print(message)
        else:
            lash_e = self._workflow_binding[0]
            message = str(message).replace("\u00b5", "u").replace("\u03bc", "u")
            lash_e.logger.info(message.encode('ascii', errors='replace').decode('ascii'))

    @contextmanager
    def workflow_session(self, lash_e, config, target_vial):
        """Temporarily borrow a controller and full phase config from a workflow."""
        if self._workflow_binding is not None:
            raise RuntimeError("A North calibration workflow session is already active")
        if config['experiment']['simulate'] != lash_e.simulate:
            raise ValueError("Protocol and controller simulation modes do not match")
        self._workflow_binding = (lash_e, deepcopy(config), target_vial)
        try:
            experiment = self._workflow_binding[1]['experiment']
            self._workflow_random = (random.Random(experiment['random_seed'])
                                     if lash_e.simulate and 'random_seed' in experiment else None)
            yield self
        finally:
            self._workflow_binding = None
            self._workflow_random = None

    def _initialize_workflow(self, cfg):
        lash_e, config, target_vial = self._workflow_binding
        experiment = config['experiment']
        liquid = experiment['liquid']
        if cfg['experiment']['liquid'] != liquid:
            raise ValueError("Engine liquid does not match the bound workflow")
        get_liquid(liquid, LIQUIDS)
        self.quality_std_threshold = experiment['quality_std_threshold_g']
        tip_type = experiment.get('north_tip_type')
        self.conditioning_volume = self.get_tip_conditioning_volume(max(experiment['volume_targets_ml']))
        robot = lash_e.nr_robot
        if tip_type:
            self.conditioning_volume = min(
                self.conditioning_volume, robot.PIPET_TIPS[tip_type]['volume'] - 0.001)
        robot.home_robot_components()
        robot.move_vial_to_location(target_vial, "clamp", 0)
        source_index = robot.normalize_vial_index(target_vial)
        if not robot.is_vial_pipetable(source_index):
            robot._ensure_vial_accessible_for_pipetting(target_vial, use_safe_location=False)
        if not LIQUIDS[liquid]['refill_pipets']:
            parameters = PipettingParameters(aspirate_speed=15, dispense_speed=5,
                                            dispense_wait_time=0.0, blowout_vol=0.5)
            robot.aspirate_from_vial(target_vial, self.conditioning_volume, move_up=False, parameters=parameters,
                                    specified_tip=tip_type)
            robot.dispense_into_vial(target_vial, self.conditioning_volume, initial_move=False, parameters=parameters)
            for cycle in range(3):
                robot.aspirate_from_vial(target_vial, self.conditioning_volume,
                                        move_to_aspirate=False, parameters=parameters, specified_tip=tip_type)
                robot.dispense_into_vial(target_vial, self.conditioning_volume,
                                        initial_move=False, parameters=parameters)
        if not lash_e.simulate:
            self._wait_for_scale_stability(lash_e)
        robot.c9.goto(robot.get_location(use_pipet=True, location_name='clamp', location_index=0))
        logger.info("North calibration protocol ready: liquid=%s, vial=%s", liquid, target_vial)
        return {
            'initialized_at': datetime.now(), 'liquid': liquid, 'lash_e': lash_e,
            'source_vial': target_vial, 'measurement_vial': target_vial,
            'swap_enabled': False, 'measurement_count': 0,
            'continuous_mass_monitoring': experiment['continuous_monitoring'],
            'max_retries_per_measurement': experiment['max_retries_per_measurement'],
            'simulate': lash_e.simulate, 'adjust_volume': experiment['adjust_volume'],
            'workflow_managed': True, 'north_tip_type': tip_type,
            'simulation_random': self._workflow_random,
        }
    
    def get_tip_conditioning_volume(self, target_volume_ml: float) -> float:
        """Calculate appropriate conditioning volume based on target pipetting volume."""
        if target_volume_ml <= 0.20:  # Small tip (200 uL)
            return min(0.200, target_volume_ml * 1.2)
        else:  # Large tip (1000 uL) 
            return min(1.000, target_volume_ml * 1.2)  
    
    def initialize(self, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Initialize hardware protocol with North Robot's internal simulation."""
        if self._workflow_binding is not None:
            return self._initialize_workflow(cfg)
               
        # Get liquid from experiment config - FAIL if missing
        if not cfg or 'experiment' not in cfg:
            raise ValueError("Missing required 'experiment' configuration section")
        
        if 'liquid' not in cfg['experiment']:
            raise ValueError("Missing required 'liquid' in experiment configuration")
        liquid = cfg['experiment']['liquid']
        get_liquid(liquid, LIQUIDS)
        
        # Volume adjustment tracking for tip carryover/evaporation
        
        
        print(f"Initializing North Robot hardware protocol for {liquid}")

        
        # Read full config directly from file to get volume targets
        try:
            config_path = Path(__file__).parent / "experiment_config.yaml"
            with open(config_path, 'r') as f:
                full_config = yaml.safe_load(f)
            
            volume_targets = full_config.get('experiment', {}).get('volume_targets_ml', [])
            print(f"Read volume targets from config: {volume_targets}")
        except Exception as e:
            print(f"Warning: Could not read config file ({e}), using fallback")
            volume_targets = []
        
        # Extract volume targets to determine tip conditioning
        if volume_targets:
            max_volume = max(volume_targets)
            # Store for use in tip conditioning
            self.conditioning_volume = self.get_tip_conditioning_volume(max_volume)
            print(f"Set conditioning volume to {self.conditioning_volume:.3f}mL based on max target {max_volume:.3f}mL")
        else:
            # Fallback to conservative default
            self.conditioning_volume = 0.05
            print("No volume targets found, using default conditioning volume 0.05mL")

        # Use hardware simulation mode (read from GUI config)
        simulate = False
        print(f"Hardware simulation mode: {simulate} (from GUI config)")
        
        # Vial management mode - swap roles when measurement vial gets too full
        SWAP = False  # If True, enables vial swapping when needed

        SINGLE_VIAL = True #True if you just want to use one vial, eg for a capped vial use "liquid_source_0"

        continuous_monitoring = True
        max_retries_per_measurement = 0

        show_gui = False

        adjust_volume = True
        print(f"Volume adjustment tracking: {adjust_volume}")
               
        # Quality control threshold for mass measurement stability (in grams)
        # Default: 0.001g (1mg) - good for most pipetting
        # For stricter control (low volume): 0.0005g (0.5mg) 
        # For lenient control (quick tests): 0.002g (2mg)
        self.quality_std_threshold = 0.1  # <<< CHANGE THIS VALUE FOR DIFFERENT QUALITY LEVELS

        if not simulate:
            import slack_agent
            slack_agent.send_slack_message("🤖 North Robot calibration/validation started!")

        
        # Initialize hardware
        try:
            # Extract parameters from config
            liquid = cfg['experiment']['liquid']
            simulate = cfg['experiment'].get('simulate', False)
            show_gui = cfg['experiment'].get('show_gui', False)
            continuous_monitoring = cfg['experiment'].get('continuous_monitoring', True)
            max_retries_per_measurement = int(cfg['experiment'].get('max_retries_per_measurement', 0))
            if max_retries_per_measurement < 0:
                max_retries_per_measurement = 0
            adjust_volume = cfg['experiment'].get('adjust_volume', True)
            
            print(f"Initializing North Robot hardware protocol for {liquid}")
            
            # Read vial names from hardware configuration file
            hardware_config_path = Path(__file__).parent / "north_robot_hardware.yaml"
            source_vial = 'water'  # fallback default
            measurement_vial = 'water'  # fallback default
            
            try:
                with open(hardware_config_path, 'r') as f:
                    hardware_config = yaml.safe_load(f)
                
                if hardware_config and 'vials' in hardware_config:
                    source_vial = hardware_config['vials'].get('source_vial', 'water')
                    measurement_vial = hardware_config['vials'].get('measurement_vial', 'water')
                    print(f"Using vials from hardware config: source='{source_vial}', measurement='{measurement_vial}'")
                else:
                    print("No vials section in hardware config, using defaults: source='water', measurement='water'")
            except Exception as e:
                print(f"Could not read hardware config ({e}), using defaults: source='water', measurement='water'")
                source_vial = cfg['experiment'].get('source_vial', 'water')  # GUI provides actual vial name
                measurement_vial = cfg['experiment'].get('measurement_vial', 'water')  # GUI provides actual vial name
                
                print(f"Using vials from config: source='{source_vial}', measurement='{measurement_vial}'")
            
            # Initialize vial file path from hardware config, fall back to default
            vial_file = "status/calibration_vials_short.csv"
            try:
                hw_vial_status = hardware_config.get("hardware_files", {}).get("vial_status")
                if hw_vial_status:
                    vial_file = hw_vial_status
            except Exception:
                pass
            
            # Initialize Lash_E coordinator
            lash_e = Lash_E(vial_file, simulate=simulate, initialize_biotek=False, show_gui=show_gui)
            
            # Validate hardware files
            #lash_e.nr_robot.check_input_file()
            #lash_e.nr_track.check_input_file()
            lash_e.nr_robot.home_robot_components()
            
            print(f"Using vials: source='{source_vial}', measurement='{measurement_vial}'")
            
            # Move measurement vial to clamp position for pipetting operations
            lash_e.nr_robot.move_vial_to_location(measurement_vial, "clamp", 0)

            #Tip Conditioning: Pre-wet tips with 4 aspirate/dispense cycles
            if liquid in LIQUIDS and LIQUIDS[liquid]['refill_pipets'] == False:
                conditioning_params = PipettingParameters(
                    aspirate_speed=15,
                    dispense_speed=5,
                    dispense_wait_time=0.0,
                    blowout_vol=0.5
                )
                lash_e.nr_robot.aspirate_from_vial(source_vial, self.conditioning_volume, move_up=False, parameters=conditioning_params)
                lash_e.nr_robot.dispense_into_vial(source_vial, self.conditioning_volume, initial_move=False, parameters=conditioning_params)
                for i in range(3):
                    lash_e.nr_robot.aspirate_from_vial(source_vial, self.conditioning_volume,  move_to_aspirate=False, parameters=conditioning_params)
                    lash_e.nr_robot.dispense_into_vial(source_vial, self.conditioning_volume, initial_move=False, parameters=conditioning_params)
                
            # Pre-uncap source vial if capped to avoid first-measurement delay
            source_vial_num = lash_e.nr_robot.normalize_vial_index(source_vial)
            if not lash_e.nr_robot.is_vial_pipetable(source_vial_num):
                print(f"Pre-uncapping source vial {source_vial} to eliminate first-measurement delay...")
                lash_e.nr_robot._ensure_vial_accessible_for_pipetting(source_vial, use_safe_location=False)
                print(f"Source vial {source_vial} is now uncapped and ready for fast measurements")
            else:
                print(f"Source vial {source_vial} already pipetable (uncapped or open cap)")
                
            # Move robot to clamp position (for measurement vial) without moving any vials
            clamp_location = lash_e.nr_robot.get_location(use_pipet=True, location_name='clamp', location_index=0)
            lash_e.nr_robot.c9.goto(clamp_location)
            print("Robot positioned at clamp for consistent measurement timing")
                
            #lash_e.nr_robot.move_home()
            
            print("READY: Hardware initialized successfully")
            
            # Initialize volume tracking if enabled
        # Note: Corrects North Robot's nominal volume tracking with actual scale measurements
            if adjust_volume:
                print("Volume adjustment tracking enabled - will correct robot volume tracking with scale measurements for tip losses")
            return {
                'initialized_at': datetime.now(),
                'liquid': liquid,
                'lash_e': lash_e,
                'source_vial': source_vial,
                'measurement_vial': measurement_vial,
                'swap_enabled': SWAP,
                'measurement_count': 0,
                'continuous_mass_monitoring': continuous_monitoring,
                'max_retries_per_measurement': max_retries_per_measurement,
                'simulate': simulate,
                'adjust_volume': adjust_volume
            }
            
        except Exception as e:
            raise RuntimeError(f"Hardware initialization failed: {e}") from e

    def _check_and_swap_vials(self, state: Dict[str, Any], swap_enabled: bool = True) -> None:
        """Check measurement vial volume and swap if needed."""
        if not swap_enabled:
            return
            
        try:
            lash_e = state['lash_e']
            measurement_vial = state['measurement_vial']
            source_vial = state['source_vial']
            
            # Check current volume in both vials
            measurement_volume = lash_e.nr_robot.get_vial_info(measurement_vial, 'vial_volume')
            source_volume = lash_e.nr_robot.get_vial_info(source_vial, 'vial_volume')
            min_source_volume = 3.0  # mL - threshold for swapping when source gets low
            
            self._report(f"STATUS: measurement_vial={measurement_vial} ({measurement_volume:.2f}mL), source_vial={source_vial} ({source_volume:.2f}mL)")
            
            # Swap when source vial gets too low (< 2 mL)
            # AND measurement vial has accumulated enough liquid to become the new source (> 1 mL)
            should_swap = (source_volume is not None and 
                          source_volume < min_source_volume and
                          measurement_volume is not None and 
                          measurement_volume > 1.0)
            
            if should_swap:
                self._report(f"SWAP: Source vial ({source_vial}) low at {source_volume:.2f}mL (< {min_source_volume}mL), measurement vial ({measurement_vial}) has {measurement_volume:.2f}mL")
                
                # First: Return the old measurement vial (at clamp) to its home position
                lash_e.nr_robot.remove_pipet()
                lash_e.nr_robot.return_vial_home(measurement_vial)
                
                # Swap the vial roles in state
                state['source_vial'] = measurement_vial  # Old measurement becomes new source
                state['measurement_vial'] = source_vial   # Old source becomes new measurement
                
                # Finally: Move the new measurement vial to clamp position
                lash_e.nr_robot.move_vial_to_location(state['measurement_vial'], "clamp", 0)

                #Tip Conditioning: Pre-wet tips with 4 aspirate/dispense cycles
                liquid = state['liquid']  # Get liquid from state
                if liquid in LIQUIDS and LIQUIDS[liquid]['refill_pipets'] == False:
                    conditioning_params = PipettingParameters(
                        aspirate_speed=15,
                        dispense_speed=5,
                        dispense_wait_time=0.0,
                        blowout_vol=0.5
                    )
                    lash_e.nr_robot.aspirate_from_vial(state['source_vial'], self.conditioning_volume, move_up=False, parameters=conditioning_params)
                    lash_e.nr_robot.dispense_into_vial(state['source_vial'], self.conditioning_volume, initial_move=False, parameters=conditioning_params)
                    for i in range(3):
                        lash_e.nr_robot.aspirate_from_vial(state['source_vial'], self.conditioning_volume, move_to_aspirate=False, parameters=conditioning_params)
                        lash_e.nr_robot.dispense_into_vial(state['source_vial'], self.conditioning_volume, initial_move=False, parameters=conditioning_params)
                    #lash_e.nr_robot.move_home()
                
                self._report(f"SWAP complete: source={state['source_vial']}, measurement={state['measurement_vial']}")
            else:
                self._report(f"NO SWAP: source_vial has {source_volume:.2f}mL (>= {min_source_volume}mL threshold) or measurement_vial has {measurement_volume:.2f}mL (<= 1.0mL)")
                
        except Exception as e:
            self._report(f"WARNING: Vial swap check failed: {e}")

    def _evaluate_measurement(self, stability_info: Dict[str, Any], std_threshold: float = 0.001,
                              report: bool = True) -> bool:
        """Evaluate if a measurement is acceptable based on stability criteria.
        
        A baseline is considered stable if:
        - Stable readings percentage > 50%, OR
        - Standard deviation < threshold
        
        Both baselines must be stable for measurement to be trustworthy.
        
        Args:
            stability_info: Dictionary with stability metrics from dispense_into_vial
            std_threshold: Maximum acceptable standard deviation in grams (default: 0.001g = 1.0mg)
            
        Returns:
            bool: True if measurement is acceptable, False if should be retried
        """
        # Check pre-baseline stability
        pre_stable_pct = (stability_info['pre_stable_count'] / max(stability_info['pre_total_count'], 1)) * 100
        pre_stable = (pre_stable_pct > 50.0) or (stability_info['pre_baseline_std'] < std_threshold)
        
        # Check post-baseline stability  
        post_stable_pct = (stability_info['post_stable_count'] / max(stability_info['post_total_count'], 1)) * 100
        post_stable = (post_stable_pct > 50.0) or (stability_info['post_baseline_std'] < std_threshold)
        
        # Both baselines must be stable
        is_acceptable = pre_stable and post_stable
        if report:
            self._report(
                f"    Quality check: pre={pre_stable_pct:.1f}% stable "
                f"(std={stability_info['pre_baseline_std']:.6f}g), "
                f"post={post_stable_pct:.1f}% stable "
                f"(std={stability_info['post_baseline_std']:.6f}g)"
            )
            self._report(
                f"    Result: {'ACCEPTABLE' if is_acceptable else 'RETRY NEEDED'} "
                f"(threshold: {std_threshold:.6f}g)"
            )
        return is_acceptable

    def _blowout_on_condition_change(self, state, volume_mL, params):
        """With a reused tip, blow out into the target vial when the volume or parameters differ from
        the previous measurement. Replicates of one condition share their residue (real error); a new
        condition must not inherit the last one's. The first measurement follows conditioning, which
        already ends with a blowout."""
        condition = (volume_mL, repr(sorted(params.items())))
        previous = state.get('last_condition')
        state['last_condition'] = condition
        if previous is None or previous == condition or LIQUIDS[state['liquid']]['refill_pipets']:
            return
        lash_e = state['lash_e']
        self._report(f"    New condition: blowing out {CONDITION_CHANGE_BLOWOUT_ML:g} mL of air before measuring")
        lash_e.nr_robot.dispense_into_vial(
            state['measurement_vial'], 0.0,
            parameters=PipettingParameters(dispense_wait_time=0.0, blowout_vol=CONDITION_CHANGE_BLOWOUT_ML),
            record_measurement=False)
        if not state['simulate']:
            self._wait_for_scale_stability(lash_e)

    def _wait_for_scale_stability(self, lash_e):
        """Wait for stable scale readings after conditioning, bounded by a timeout."""
        deadline = time.monotonic() + SCALE_SETTLE_MAX_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._report(
                    f"Scale did not stabilize within {SCALE_SETTLE_MAX_SECONDS:g}s; "
                    "continuing with measurement quality checks"
                )
                return False
            try:
                readings = lash_e.nr_robot.monitor_weight_over_time(
                    min(SCALE_SETTLE_CHECK_SECONDS, remaining))
            except Exception as error:
                self._report(
                    f"Scale stability pre-check failed ({error}); "
                    "continuing with measurement quality checks"
                )
                return False

            masses = [reading['mass_g'] for reading in readings
                      if reading.get('mass_g') is not None]
            stability_info = {
                'pre_stable_count': sum(bool(reading.get('steady_status')) for reading in readings),
                'pre_total_count': len(readings),
                'pre_baseline_std': statistics.stdev(masses) if len(masses) > 1 else math.inf,
                'post_stable_count': sum(bool(reading.get('steady_status')) for reading in readings),
                'post_total_count': len(readings),
                'post_baseline_std': statistics.stdev(masses) if len(masses) > 1 else math.inf,
            }
            if len(masses) > 1 and self._evaluate_measurement(
                    stability_info, self.quality_std_threshold, report=False):
                self._report("Scale stabilized; continuing with calibration")
                return True

    def validate_workflow_capacity(self, volume_ml, params, tip_type=None):
        """Enforce the North tip constraints for compensated measurement inputs."""
        hardware = params['parameters'] if isinstance(params.get('parameters'), dict) else params
        tip_type = tip_type or (self._workflow_binding[1]['experiment'].get('north_tip_type')
                                if self._workflow_binding else None)
        tip_capacity = (self._workflow_binding[0].nr_robot.PIPET_TIPS[tip_type]['volume']
                        if tip_type and self._workflow_binding else
                        (1.0 if tip_type == 'large_tip' else 0.2) if tip_type else
                        (0.2 if volume_ml < 0.2 else 1.0))
        liquid_total = volume_ml + params['overaspirate_vol'] + hardware['post_asp_air_vol']
        if liquid_total > tip_capacity + 1e-9:
            raise ValueError("Measurement parameters exceed North tip capacity")
        if liquid_total + hardware['pre_asp_air_vol'] > 1.0 + 1e-9:
            raise ValueError("Measurement parameters exceed North maximum safe volume")

    def measure(self, state: Dict[str, Any], volume_mL: float, params: Dict[str, Any], replicates: int = 1) -> List[Dict[str, Any]]:
        """Perform hardware measurement with given parameters."""
        hw_params = params['parameters'] if isinstance(params.get('parameters'), dict) else params
        if state.get('workflow_managed', False):
            required = ('aspirate_speed', 'dispense_speed', 'aspirate_wait_time',
                        'dispense_wait_time', 'pre_asp_air_vol', 'retract_speed',
                        'blowout_vol', 'post_asp_air_vol', 'post_retract_wait_time',
                        'asp_disp_cycles', 'overaspirate_vol')
            for name in required:
                source = params if name == 'overaspirate_vol' else hw_params
                if name not in source:
                    raise ValueError(f"Missing required pipetting parameter: {name}")
                value = source[name]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError(f"Pipetting parameter {name} must be a finite real number")
            self.validate_workflow_capacity(volume_mL, params)
            if state['simulate'] and state['simulation_random'] is None:
                raise ValueError("Workflow simulation measurement requires experiment.random_seed")

        # Check if we need to swap vials before pipetting
        self._check_and_swap_vials(state, swap_enabled=state.get('swap_enabled', False))
        self._blowout_on_condition_change(state, volume_mL, params)
        
        results = []
        lash_e = state['lash_e']

        if state.get('continuous_mass_monitoring', True):
            continuous_mass_monitoring=True
            save_mass_data=True
        else:
            continuous_mass_monitoring=False
            save_mass_data=False
        
        for rep in range(replicates):
            start_time = datetime.now()
            
            # Convert volume to microliters
            volume_uL = volume_mL * 1000
            
            # Extract parameters from nested structure
            hw_params = params.get('parameters', {}) if isinstance(params.get('parameters'), dict) else params
            
            # Extract pipetting parameters with safe fallbacks
            try:
                pipet_params = {
                    'aspirate_speed': hw_params.get('aspirate_speed', 10),
                    'dispense_speed': hw_params.get('dispense_speed', 10), 
                    'aspirate_wait_time': hw_params.get('aspirate_wait_time', 0.0),
                    'dispense_wait_time': hw_params.get('dispense_wait_time', 1.5),
                    'pre_asp_air_vol': hw_params.get('pre_asp_air_vol', 0.0),
                    'retract_speed': hw_params.get('retract_speed', 5.0),
                    'blowout_vol': hw_params.get('blowout_vol', 0.0),
                    'post_asp_air_vol': hw_params.get('post_asp_air_vol', 0.0),
                    'post_retract_wait_time': hw_params.get('post_retract_wait_time', 0.0),
                    'overaspirate_vol': params.get('overaspirate_vol', 0.0),  # This is at top level
                    'asp_disp_cycles': hw_params.get('asp_disp_cycles', 0)
                }
            except KeyError as e:
                raise ValueError(f"Missing required parameter structure - params dict malformed: {e}") from e
            
            self._report(f"  Rep {rep+1}/{replicates}: {volume_uL:.1f}uL with params {pipet_params}")
            
            # Perform pipetting operation: aspirate from source, dispense into measurement vial
            source_vial = state['source_vial']
            measurement_vial = state['measurement_vial']
            simulate = state['simulate']
            
            # Volume adjustment tracking - get initial source volume before pipetting  
            source_volume_before = None
            before_mass_g = 0.0
            if state.get('adjust_volume', False) and not simulate:
                try:
                    # Get initial source volume from robot tracking
                    source_volume_before = lash_e.nr_robot.get_vial_info(source_vial, 'vial_volume')
                    
                    # Move source vial to scale position and read mass
                    lash_e.nr_robot.move_vial_to_location(source_vial, "clamp", 0)
                    before_mass_g = lash_e.nr_robot.c9.read_steady_scale()
                    self._report(f"    Before: source={source_volume_before:.3f}mL, source_mass={before_mass_g:.6f}g")
                except Exception as e:
                    self._report(f"    Warning: Could not get initial state for volume adjustment: {e}")
           
            if not simulate:
                # Real hardware measurements with quality-controlled retry loop
                max_retries = int(state.get('max_retries_per_measurement', 0))
                retry_count = 0
                measurement_acceptable = False
                
                while not measurement_acceptable and retry_count <= max_retries:
                    if retry_count > 0:
                        self._report(f"    Retry attempt {retry_count}/{max_retries}")
                    
                    # Start timing just before the successful measurement attempt
                    rep_start = time.perf_counter()
                    
                    # Aspirate from source vial
                    lash_e.nr_robot.aspirate_from_vial(source_vial, volume_mL, parameters=pipet_params,
                                                       specified_tip=state.get('north_tip_type'))
                    
                    # Dispense into measurement vial and measure weight
                    dispense_result = lash_e.nr_robot.dispense_into_vial(
                        measurement_vial, volume_mL, parameters=pipet_params, measure_weight=True,
                        continuous_mass_monitoring=continuous_mass_monitoring, save_mass_data=save_mass_data,
                        record_measurement=False
                    )
                    
                    # Handle new return format (mass, stability_info)
                    if isinstance(dispense_result, tuple):
                        measured_mass_g, stability_info = dispense_result
                        # Evaluate measurement quality if continuous monitoring was used
                        if continuous_mass_monitoring:
                            measurement_acceptable = self._evaluate_measurement(
                                stability_info, self.quality_std_threshold)
                        else:
                            measurement_acceptable = True  # Accept single-point measurements
                    else:
                        # Backwards compatibility - old format returns just mass
                        measured_mass_g = dispense_result
                        stability_info = None
                        measurement_acceptable = True
                    
                    retry_count += 1
                    # Check if pipet removal is needed for this liquid (viscous liquids)
                    if LIQUIDS[state['liquid']]['refill_pipets']:
                        lash_e.nr_robot.remove_pipet()
                        self._report(f"    Removed pipet (refill_pipets=True for {state['liquid']})")
                        
                    if not measurement_acceptable and retry_count <= max_retries:
                        self._report(f"    WARNING! Measurement quality insufficient, retrying...")
                
                # Convert mass to volume using liquid density
                liquid = state['liquid']
                density_g_mL = get_liquid(liquid, LIQUIDS)['density']
                if not simulate: 
                    measured_volume_mL = measured_mass_g / density_g_mL  # mass (g) / density (g/mL) = volume (mL)
                    measured_mass_mg = measured_mass_g * 1000  # Convert g to mg for display
                else:
                    measured_mass_mg = 0.0
                    measured_volume_mL = 0.0
                
                self._report(f"    Mass: {measured_mass_mg:.2f}mg -> Volume: {measured_volume_mL*1000:.2f}uL (density: {density_g_mL:.3f}g/mL)")
                
                # Volume adjustment tracking - correct robot's source vial tracking with actual measured changes
                if state.get('adjust_volume', False) and before_mass_g > 0 and source_volume_before is not None:
                    try:
                        # Move source vial back to scale and measure actual mass change
                        lash_e.nr_robot.move_vial_to_location(source_vial, "clamp", 0)
                        after_mass_g = lash_e.nr_robot.c9.read_steady_scale()
                        actual_mass_consumed_g = before_mass_g - after_mass_g
                        actual_volume_consumed_ml = actual_mass_consumed_g / density_g_mL
                        
                        # Get source vial index for direct VIAL_DF access
                        source_vial_index = lash_e.nr_robot.get_vial_index_from_name(source_vial)
                        
                        # Safety check: Only apply correction if mass difference is reasonable (< 300mg)
                        max_reasonable_mass_g = 0.3  # 300mg threshold
                        if abs(actual_mass_consumed_g) > max_reasonable_mass_g:
                            self._report(f"    WARNING: IGNORING volume correction: Mass change {actual_mass_consumed_g*1000:.1f}mg exceeds {max_reasonable_mass_g*1000:.0f}mg threshold")
                            self._report(f"    Keeping robot's nominal volume tracking (likely scale positioning issue)")
                        else:
                            # Calculate corrected source volume based on actual consumption
                            corrected_source_volume = source_volume_before - actual_volume_consumed_ml

                            # Pipetting can never add liquid to the source vial (net change is ~0
                            # when source == measurement vial), so a mass *gain* is scale noise.
                            # Clamp to the pre-measurement volume and the vial's capacity so noise
                            # cannot ratchet tracking above the dispense capacity check.
                            upper_bound = source_volume_before
                            try:
                                source_location = lash_e.nr_robot.get_vial_info(source_vial, 'location')
                                max_vial_volume = lash_e.nr_robot.get_config_parameter(
                                    'vial_positions', source_location, 'vial_volume', error_on_missing=False)
                                if max_vial_volume is not None:
                                    upper_bound = min(upper_bound, float(max_vial_volume))
                            except Exception:
                                pass
                            if corrected_source_volume > upper_bound:
                                self._report(f"    Clamping source volume {corrected_source_volume:.6f}mL -> {upper_bound:.6f}mL (mass gain {-actual_mass_consumed_g*1000:.2f}mg treated as scale noise)")
                                corrected_source_volume = upper_bound
                            corrected_source_volume = max(corrected_source_volume, 0.0)

                            # Manually override robot's source volume tracking with actual measurement
                            if source_vial_index is not None:
                                lash_e.nr_robot.VIAL_DF.at[source_vial_index, 'vial_volume'] = corrected_source_volume
                                self._report(f"    Corrected source: {corrected_source_volume:.6f}mL (actual consumed: {actual_volume_consumed_ml*1000:.2f}µL vs nominal {volume_mL*1000:.2f}µL)")
                            
                            # Save the corrected volume
                            lash_e.nr_robot.save_robot_status()
                            
                            # Warning if source volume is getting low
                            if corrected_source_volume < 0.5:
                                self._report(f"    WARNING: Source vial volume low: {corrected_source_volume:.3f}mL remaining")
                        
                    except Exception as e:
                        self._report(f"    Warning: Could not correct volume tracking: {e}")
                
                
                
            else:
                # Routine simulation: small delivery bias + overaspirate + noise.
                # Large shortfalls belong in explicit fault/regression scenarios,
                # rather than making ordinary high-volume calibration infeasible.
                import random
                
                # Start timing for simulation
                rep_start = time.perf_counter()
                
                # Still call the robot methods for vial tracking, but ignore measurement result
                lash_e.nr_robot.aspirate_from_vial(source_vial, volume_mL, parameters=pipet_params)
                lash_e.nr_robot.dispense_into_vial(
                    measurement_vial, volume_mL, parameters=pipet_params, measure_weight=True,
                    record_measurement=False
                )
                
                # Basic simulation logic
                base_efficiency = 0.995  # 0.5% shortfall before calibration
                overaspirate_effect = pipet_params['overaspirate_vol'] * 1000  # Convert to uL
                noise_source = state['simulation_random'] if state.get('workflow_managed', False) else random
                noise = noise_source.uniform(-0.001, 0.001) * volume_mL  # +/-0.1% noise
                
                # Simple formula: base efficiency + overaspirate helps + noise
                simulated_volume_mL = (volume_mL * base_efficiency) + (overaspirate_effect / 1000) + noise
                simulated_volume_mL = max(simulated_volume_mL, 0)  # Can't be negative
                
                measured_volume_mL = simulated_volume_mL
            
            # Convert to microliters for display
            measured_volume_uL = measured_volume_mL * 1000
            
            rep_end = time.perf_counter()
            end_time = datetime.now()
            elapsed_s = rep_end - rep_start
            
            # Increment measurement counter
            state['measurement_count'] += 1
            
            result = {
                'replicate': rep + 1,
                'volume': measured_volume_mL,
                'elapsed_s': elapsed_s,
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'target_volume_mL': volume_mL,
                'measured_volume_uL': measured_volume_uL,
                'target_volume_uL': volume_uL,
                'measurement_budget_consumed': retry_count if not simulate else 1,  # Budget units consumed for this measurement
                **pipet_params  # Echo back parameters
            }
            
            # Add volume tracking info if enabled (use actual corrected volumes)
            if state.get('adjust_volume', False):
                try:
                    current_volume = lash_e.nr_robot.get_vial_info(source_vial, 'vial_volume')
                    result['source_volume_remaining_ml'] = current_volume
                except Exception as e:
                    self._report(f"    Warning: Could not get current source volume for results: {e}")
            
            results.append(result)
            self._report(f"    Measured: {measured_volume_uL:.1f}uL (target: {volume_uL:.1f}uL) in {elapsed_s:.2f}s")
            self._report()  # Add visual separation between measurement cycles
        
        return results

    def wrapup(self, state: Dict[str, Any], skip_physical_cleanup: bool = False) -> None:
        """Clean up hardware resources.
        
        Args:
            state: Protocol state dictionary
            skip_physical_cleanup: If True, skip robot movements (for optimization handoff)
        """
        
        lash_e = state.get('lash_e')
        if state.get('workflow_managed', False):
            if not skip_physical_cleanup and not state.get('physical_cleanup_done', False):
                lash_e.nr_robot.remove_pipet()
                lash_e.nr_robot.return_vial_home(state['measurement_vial'])
                lash_e.nr_robot.move_home()
                state['physical_cleanup_done'] = True
            logger.info("North protocol phase cleanup complete; workflow retains controller")
            return True
        if lash_e:
            try:
                if not skip_physical_cleanup:
                    # Move robot to safe position (only if not handing off to optimization)
                    lash_e.nr_robot.remove_pipet()
                    lash_e.nr_robot.return_vial_home(state['measurement_vial'])
                    lash_e.nr_robot.move_home()
                    print(f"COMPLETE: Hardware cleanup completed. Total measurements: {state.get('measurement_count', 0)}")
                else:
                    print("OPTIMIZE: Skipping physical cleanup - handing off to optimization subprocess")
                               
                # Send slack notification
                try:
                    if not state.get('simulate', True) and not skip_physical_cleanup:
                        import slack_agent
                        slack_agent.send_slack_message("🤖 North Robot calibration finished! All measurements completed.")
                except Exception as e:
                    print(f"WARNING: Slack notification failed: {e}")
                
            except Exception as e:
                print(f"WARNING: Hardware cleanup warning: {e}")
                
            finally:
                # CRITICAL: Always close serial connection (needed for both cases)
                try:
                    print("CLEANUP: Closing North Robot serial connection...")
                    # Use the correct API: network.disconnect() 
                    lash_e.nr_robot.c9.network.disconnect()
                    print("CLEANUP: Serial connection closed via network.disconnect() - port released for optimization")
                except Exception as e:
                    print(f"WARNING: Failed to close serial connection: {e}")
                    # Fallback: just release the object
                    try:
                        del state['lash_e']
                        print("CLEANUP: Fallback - Lash_E object released for garbage collection")
                    except Exception as e2:
                        print(f"WARNING: All cleanup methods failed: {e2}")

    def get_parameter_constraints(self, target_volume_ml: float, tip_type=None) -> List[str]:
        """Get hardware-specific parameter constraints for North Robot system."""
        constraints = []
        
        # North Robot tip volume constraint
        # Use 0.2 mL tips for volumes < 200 uL, otherwise 1.0 mL tips
        # Fixed: 200 uL exactly should use large tips to allow overaspiration
        tip_type = tip_type or (self._workflow_binding[1]['experiment'].get('north_tip_type')
                                if self._workflow_binding else None)
        if tip_type:
            tip_volume_ml = (self._workflow_binding[0].nr_robot.PIPET_TIPS[tip_type]['volume']
                             if self._workflow_binding else
                             1.0 if tip_type == 'large_tip' else 0.2)
        elif target_volume_ml < 0.20:  # Less than 200 uL (not equal)
            tip_volume_ml = 0.2
        else:
            tip_volume_ml = 1.0
        
        # Available tip capacity after target volume
        available_capacity = tip_volume_ml - target_volume_ml
        
        # CRITICAL: All air volumes + overaspirate must fit in remaining tip capacity
        # This prevents physical tip overflow
        constraints.append(f"post_asp_air_vol + overaspirate_vol <= {available_capacity:.6f}")
        
        # Secondary constraint: Total volume cannot exceed maximum safe volume (1.0 mL)
        max_safe_volume = 1.0 - target_volume_ml
        constraints.append(f"pre_asp_air_vol + post_asp_air_vol + overaspirate_vol <= {max_safe_volume:.6f}")
        
        return constraints
    
    def get_source_volume_remaining(self, state: Dict[str, Any]) -> Optional[float]:
        """Get the current remaining volume in the source vial (corrected for actual consumption).
        
        Args:
            state: Current protocol state from initialize()
            
        Returns:
            float: Remaining volume in mL, or None if volume tracking disabled
        """
        if state.get('adjust_volume', False) and state.get('lash_e'):
            try:
                source_vial = state.get('source_vial')
                return state['lash_e'].nr_robot.get_vial_info(source_vial, 'vial_volume')
            except Exception:
                return None
        return None


# Export the protocol instance for clean importing
protocol_instance = HardwareCalibrationProtocol()
