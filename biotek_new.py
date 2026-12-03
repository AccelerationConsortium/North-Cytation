"""
Biotek Cytation5 Plate Reader Interface

This module provides a Python wrapper for controlling the Biotek Cytation5 plate reader.
It handles plate reading operations, protocol execution, and data extraction for both
spectral analysis and endpoint measurements.

Key Features:
- Automated plate carrier control (in/out)
- Protocol execution with well selection
- Support for spectral scans and endpoint reads
- Data extraction and formatting to pandas DataFrames
- Simulation mode for testing without hardware

Dependencies:
- biotek_driver: Biotek's proprietary driver (required for hardware mode)
- pandas: Data manipulation and analysis
- xml.etree.ElementTree: XML parsing for protocol configuration

Author: North Robotics
Date: October 2025
"""

import time
import string
import pandas as pd
import xml.etree.ElementTree as ET

# Shakes set from code (2026-12-02). Gen5 needs a read in every protocol, so a shake runs as
# the plain absorbance file for the plate size with a shake step put in front; that read
# covers the whole plate (a changed procedure loses runtime well selection) and its data are
# thrown away. Default shake (Owen, 2026-12-02): double orbital, 3 mm, fast, as
# Color_Matching_Peaks_96.prt; shake_5.prt was orbital 4 mm fast (mode="Orbital", displacement_mm=4).
SHAKE_BASE_PROTOCOLS = {
    "96 WELL PLATE": r"C:\Protocols\CMC_Absorbance_96.prt",
    "48 WELL PLATE": r"C:\Protocols\CMC_Absorbance_48.prt",
    "24 WELL PLATE": r"C:\Protocols\CMC_Absorbance_24.prt",
}
SHAKE_MODES = ("Orbital", "DoubleOrbital", "Linear")
# Gen5 rejects these when settings are sent back (SetProcedure), so they are removed.
_SET_PROCEDURE_UNSUPPORTED = ("WellSelection", "Options")


def shake_procedure_xml(base_xml, seconds, mode="DoubleOrbital", displacement_mm=3, orbital_speed="Fast"):
    """base_xml's procedure with one shake step first (any old shake or delay steps removed)."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 3600:
        raise ValueError(f"Shake seconds must be a number above 0 and at most 3600, not {seconds!r}")
    if mode not in SHAKE_MODES:
        raise ValueError(f"Shake mode must be one of {SHAKE_MODES}, not {mode!r}")
    root = ET.fromstring(base_xml)
    for tag in _SET_PROCEDURE_UNSUPPORTED:
        for el in root.findall(tag):
            root.remove(el)
    steps = root.find("StepList")
    if steps is None or steps.find("ReadStep") is None:
        raise ValueError("Shake base protocol has no read step")
    for el in list(steps):
        if el.tag in ("ShakeStep", "DelayStep"):
            steps.remove(el)
    shake = ET.Element("ShakeStep")
    ET.SubElement(shake, "Mode").text = mode
    ET.SubElement(shake, "DurationSec").text = f"{float(seconds):.3f}"
    ET.SubElement(shake, "DisplacementMM").text = str(displacement_mm)
    if mode != "Linear":
        ET.SubElement(shake, "OrbitalSpeed").text = orbital_speed
    steps.insert(0, shake)
    return ET.tostring(root, encoding="unicode")


def shake_seconds_in(procedure_xml):
    """Seconds of the first shake step in a procedure, or None."""
    text = ET.fromstring(procedure_xml).findtext("StepList/ShakeStep/DurationSec")
    return float(text) if text else None


class Biotek_Wrapper:
    """
    Python wrapper for Biotek Cytation5 plate reader control.
    
    This class provides high-level methods for operating the Biotek Cytation5,
    including plate handling, protocol execution, and data retrieval.
    
    Attributes:
        biotek: Biotek driver instance (or mock in simulation mode)
        logger: Logger instance for debugging and status messages
        build_bti_partial_plate_xml: Function to build XML for partial plate reads
    """
    
    biotek = None
    
    def _log(self, level, message):
        """
        Safe logging helper that only logs if a logger is available.
        
        Args:
            level (str): Log level ('debug', 'info', 'warning', 'error')
            message (str): Message to log
        """
        if self.logger:
            getattr(self.logger, level)(message)
    
    def _notify_not_connected(self):
        """Best-effort Slack message before waiting for the operator; never raises.

        Only when someone could answer the prompt (a console). Without one (the scheduler),
        input() fails straight away and the scheduler's own "failed" message reports it.
        """
        try:
            import sys
            if not (sys.stdin and sys.stdin.isatty()):
                return
            import slack_agent
            slack_agent.safe_send_slack_message(
                "Cytation not connected: power-cycle it (about 5 minutes), then restart the run.")
        except Exception as error:
            self._log('warning', f"Slack message about the Cytation not sent: {error}")

    @staticmethod
    def _gen5_error_message(monitor):
        """Gen5's own reason for a failed read, from the read monitor; "" if it can't be read.

        Never raises. Not yet tried against the real driver: if the call names differ,
        this just returns "" and the read error is reported as before.
        """
        try:
            count = monitor.errors_count
            count = count() if callable(count) else count
            messages = []
            for index in range(1, int(count) + 1):
                try:
                    messages.append(str(monitor.get_error_message(index)))
                except Exception:
                    pass
            return "; ".join(m for m in messages if m)
        except Exception:
            return ""

    def __init__(self, ComPort=4, simulate=False, logger=None):
        """
        Initialize the Biotek wrapper.
        
        Args:
            ComPort (int): Serial communication port number (default: 4)
            simulate (bool): If True, use mock objects instead of real hardware
            logger: Logger instance for debugging and status tracking (optional)
                   If None, logging will be disabled
            
        Raises:
            RuntimeError: If hardware connection fails in non-simulation mode
        """
        self.logger = logger
        self.simulate = simulate

        if not simulate:
            from biotek_driver.biotek import Biotek
            from biotek_driver.xml_builders.partial_plate_builder import build_bti_partial_plate_xml
            self.biotek = Biotek(reader_name="Cytation5", communication="serial", com_port=ComPort)
            self.build_bti_partial_plate_xml = build_bti_partial_plate_xml
        else:
            from unittest.mock import MagicMock
            self.biotek = MagicMock()
            self.build_bti_partial_plate_xml = None
            
        status = self.biotek.get_reader_status()
        self._log('debug', f"Current reader status: {status}")
        if status == 0:
            self._log('info', 'Cytation5 is connected and ready')
        elif not simulate:
            self._log('error', "Cytation5 not connected... May need to restart")
            if not self.simulate:
                self._notify_not_connected()
                try:
                    input("Error: Cytation5 not connected. Please check connection and restart if needed. Press Enter to continue...")
                except BaseException as error:
                    # Same error as before (e.g. EOFError with no console); tagged for the run's error record
                    error.error_code = "CYTATION_NOT_CONNECTED"
                    raise
            else:
                self._log('warning', "SIMULATION MODE: Would pause for Cytation5 connection error")
            
    def CarrierIn(self, plate_type="96 WELL PLATE", use_lid=False):
        """
        Move the plate carrier into the reader.
        
        Args:
            plate_type (str): Type of plate to expect ("96 WELL PLATE", "48 WELL PLATE", or "24 WELL PLATE")
            use_lid (bool): Whether the plate has a lid (default: False)
        """
        self.biotek.carrier_in(plate_type_name=plate_type, lid_on_plate=use_lid)
        
    def CarrierOut(self):
        """Move the plate carrier out of the reader for plate access."""
        self.biotek.carrier_out()
    
    def monitor_plate_read(self, plate):
        """
        Monitor a plate read operation until completion.
        
        Continuously checks the read status and waits for completion.
        Handles various read states including completion, abortion, and errors.
        
        Args:
            plate: Biotek plate object with an active read operation
            
        Raises:
            RuntimeError: If read fails to start, is aborted, or encounters an error
        """
        # Start an actual read
        monitor = plate.start_read()
        if not monitor:
            self._log('error', "Failed to start read.")
            raise RuntimeError("Failed to start plate read")
        else:
            self._log('info', "Read started. Waiting for completion...")

            while True:
                rstatus = plate.read_status
                if rstatus == 5:
                    self._log('info', "Plate read completed successfully.")
                    break
                elif rstatus == 2:
                    self._log('warning', "Plate read was aborted.")
                    raise RuntimeError("Plate read was aborted")
                elif rstatus == 3:
                    self._log('warning', "Plate read is paused (waiting).")
                    # Continue waiting for read to resume
                elif rstatus == 4:
                    reason = self._gen5_error_message(monitor)
                    self._log('error', f"Plate read error encountered.{' Gen5: ' + reason if reason else ''}")
                    raise RuntimeError(f"Plate read error encountered{' (Gen5: ' + reason + ')' if reason else ''}")

                time.sleep(2)  # Check status every 2 seconds

    def extract_measurement_parameters(self, plate):
        """
        Extract measurement parameters from the plate's XML procedure.
        
        Parses the protocol XML to determine what measurements are being taken,
        including wavelengths for absorbance or excitation/emission pairs for fluorescence.
        
        Args:
            plate: Biotek plate object with loaded procedure
            
        Returns:
            list: List of measurement parameter strings (e.g., ['280', '485_528'])
        """
        self._log('debug', "Extracting measurement parameters from plate procedure.") 
        current_procedure = plate.get_procedure()
        root = ET.fromstring(current_procedure)

        results = []

        for measurement in root.findall(".//Measurement"):
            wavelength = measurement.find("Wavelength")
            excitation = measurement.find("Excitation")
            emission = measurement.find("Emission")

            if wavelength is not None:
                # Absorbance measurement - single wavelength
                results.append(wavelength.text.strip())
            elif excitation is not None and emission is not None:
                # Fluorescence measurement - excitation/emission pair
                ex_val = excitation.text.split('/')[0].strip()
                em_val = emission.text.split('/')[0].strip()
                results.append(f"{ex_val}_{em_val}")

        return results

    def get_wavelengths_from_plate(self, plate):
        """
        Extract wavelength range from spectral scan procedure.
        
        Parses the protocol XML to get the wavelength scan parameters
        and generates the complete list of wavelengths to be measured.
        Absorbance spectra use Wavelength<Start|Stop|Step>nm; fluorescence spectra use
        Emission... (emission scan) or Excitation... (excitation scan), where a value can
        carry its bandwidth ("490/20" means 490 nm, 20 nm band).

        Args:
            plate: Biotek plate object with spectral scan procedure

        Returns:
            list: List of wavelength values (e.g., [280, 285, 290, ...])
        """
        current_procedure = plate.get_procedure()
        root = ET.fromstring(current_procedure)

        def nm(tag):
            return int(float(root.find(f".//{tag}").text.split("/")[0]))

        for scan in ("Wavelength", "Emission", "Excitation"):
            if root.find(f".//{scan}Startnm") is not None:
                break
        else:
            raise ValueError("Spectrum protocol has no Wavelength, Emission or Excitation start/stop/step")
        start_nm = nm(f"{scan}Startnm")
        stop_nm = nm(f"{scan}Stopnm")
        step_nm = nm(f"{scan}Stepnm")

        # Generate complete wavelength list
        wavelengths = list(range(start_nm, stop_nm + 1, step_nm))

        return wavelengths

    def run_plate(self, plate, wells, prot_type):
        """
        Execute a plate read operation on specified wells.
        
        Configures the plate for partial read, executes the protocol,
        and extracts the measurement data into a pandas DataFrame.
        
        Args:
            plate: Biotek plate object with loaded procedure
            wells (list): List of well labels to read (e.g., ['A1', 'A2', 'B1'])
            prot_type (str): Protocol type - either 'spectra' or 'read'
            
        Returns:
            pandas.DataFrame: Measurement data with wells as columns/rows
                - For 'spectra': Wavelengths as index, wells as columns
                - For 'read': Wells as index, measurement types as columns
                
        Returns:
            None: If plate operation fails
        """
        self._log('info', f"Running plate with wells: {wells} and protocol type: {prot_type}")
        plate_data = pd.DataFrame()
        plate.keep_plate_in_after_read()
        
        if not plate:
            self._log('error', "Failed to add a plate. Possibly a multi-plate assay.")
            return None
            
        if prot_type == "spectra":
            # For spectral scans, get the wavelength range
            wavelengths = self.get_wavelengths_from_plate(plate)
            plate_data['Wavelengths'] = wavelengths

        # Configure partial plate for selected wells only
        random_well_xml = self.build_bti_partial_plate_xml(single_block=False, wells=wells)
        plate.set_partial_plate(random_well_xml)

        # Execute the read and monitor until completion
        self.monitor_plate_read(plate)

        # Extract and organize the measurement data
        if prot_type == "spectra":
            # Spectral data: each well gets a column of intensity values
            for well in wells:
                results = plate.get_raw_data()
                plate_data[well] = (results[1]['value']) 
        elif prot_type == "read":
            # Endpoint data: extract measurement types and values
            measurement_params = self.extract_measurement_parameters(plate)
            self._log('debug', f"Measurement types: {measurement_params}")
            
            for measurement_type in measurement_params:
                results = plate.get_raw_data()
                for i, well in enumerate(wells):
                    plate_data.at[well, measurement_type] = (list(results[1]['value'])[i])
                    
        return plate_data
    
    def determine_read_type(self, plate):
        """
        Determine the type of read protocol loaded on the plate.
        
        Analyzes the XML procedure to classify the measurement type.
        
        Args:
            plate: Biotek plate object with loaded procedure
            
        Returns:
            str: Protocol type - 'spectra', 'read', or 'Unknown'
                - 'spectra': Wavelength scanning (spectral analysis)
                - 'read': Endpoint measurements (absorbance/fluorescence)
                - 'Unknown': Unrecognized protocol format
        """
        current_procedure = plate.get_procedure()
        root = ET.fromstring(current_procedure)

        # Find the ReadStep element to determine protocol type
        read_step = root.find(".//ReadStep")
        if read_step is None:
            return "Unknown"

        # Get detection and read type parameters
        detection = read_step.findtext("Detection")
        read_type = read_step.findtext("ReadType")

        # Classify based on read type
        if read_type == "Spectrum":
            return "spectra"
        elif read_type == "EndPoint":
            return "read"
        else:
            return "Unknown"

    def run_protocol(self, protocol_path, wells=None, plate_type="96 WELL PLATE", plate_setup=None):
        """
        Execute a complete protocol file on specified wells.
        
        Loads a Biotek protocol file (.prt) and executes it on the specified wells.
        Handles well grouping for sequential reads and combines data appropriately.
        
        Args:
            protocol_path (str): Path to the Biotek protocol file (.prt)
            wells (list, optional): List of well indices to measure (0-based)
                If None, measures all wells according to protocol
            plate_type (str): Plate format - "96 WELL PLATE", "48 WELL PLATE", or "24 WELL PLATE"
            plate_setup (callable, optional): Inspect or update the newly added
                Gen5 plate procedure before the normal read path. Defaults to no action.
            
        Returns:
            pandas.DataFrame: Combined measurement data from all wells
                - For spectral protocols: Wavelengths vs wells
                - For endpoint protocols: Wells vs measurement parameters
                
        Raises:
            RuntimeError: If experiment creation fails
        """
        self.biotek.app.data_export_enabled = True
        if not self.simulate:
            experiment = self.biotek.new_experiment(protocol_path)
            protocol_data = pd.DataFrame()

            if experiment:
                self._log('debug', "Experiment created successfully.")
                self._log('debug', f"Experiment Protocol Type: {experiment.protocol_type}")
                plates = experiment.plates
                
                if wells is not None:
                    # Group wells for sequential reads (handles plate layout constraints)
                    grouped_wells = self.group_wells(wells, plate_type)
                else:
                    # Use all wells if none specified
                    plate_layouts = {
                        "96 WELL PLATE": (96, 12),
                        "96 QUARTZ LID": (96, 12),
                        "48 WELL PLATE": (48, 8),
                        "24 WELL PLATE": (24, 6),
                    }
                    if plate_type not in plate_layouts:
                        raise ValueError(f"Unsupported plate type: {plate_type}")
                    well_count, columns = plate_layouts[plate_type]
                    grouped_wells = [self.well_index_to_label(i, columns) for i in range(well_count)]
                    grouped_wells = [grouped_wells]  # Single group with all wells
                    
                # Process each group of wells sequentially
                for well_group in grouped_wells:
                    plate = plates.add()
                    if plate_setup is not None:
                        plate_setup(plate)
                    prot_type = self.determine_read_type(plate)
                    data_group = self.run_plate(plate, well_group, prot_type=prot_type)
                    
                    # Combine data based on protocol type
                    if protocol_data.empty:
                        protocol_data = data_group
                    elif prot_type == "spectra":
                        # Merge spectral data on wavelength column
                        protocol_data = protocol_data.merge(data_group, on="Wavelengths", how='outer')     
                    elif prot_type == "read":
                        # Concatenate endpoint data
                        protocol_data = pd.concat([protocol_data, data_group])      
            else:
                self._log('error', "Experiment creation failed.")
                raise RuntimeError("Failed to create experiment from protocol file")
        else:
            return None

        return protocol_data

    def run_image_protocol(self, protocol_path, wells):
        """Image the given wells (labels, e.g. ['A1', 'B7']) in ONE read with an imaging protocol.

        Unlike run_protocol, wells are not split into row groups: Gen5 images any well list in one
        read (tested 2026-12-02: 9 scattered wells in 61 s vs 34 s per well read separately).
        Gen5 saves the images itself, in its image folder (robot_state/measurements.yaml image_folder);
        nothing is returned. Simulation does nothing.
        """
        if self.simulate:
            return None
        experiment = self.biotek.new_experiment(protocol_path)
        if not experiment:
            raise RuntimeError(f"Failed to create experiment from imaging protocol {protocol_path}")
        plate = experiment.plates.add()
        self.run_plate(plate, list(wells), prot_type="image")
        return None

    def shake(self, seconds, plate_type="96 WELL PLATE", mode="DoubleOrbital", displacement_mm=3,
              orbital_speed="Fast"):
        """Shake the plate in the reader for `seconds`, set from code (no shake .prt file).

        Runs SHAKE_BASE_PROTOCOLS[plate_type] with a shake step put first. Gen5 needs a read in
        every protocol, so the base file's read runs afterwards over the whole plate (~25 s) and
        its data are discarded. The plate stays in the reader. Raises if Gen5 refuses the shake
        or reports back a different length.
        """
        if plate_type not in SHAKE_BASE_PROTOCOLS:
            raise ValueError(f"No shake base protocol for plate type {plate_type!r}")
        base = SHAKE_BASE_PROTOCOLS[plate_type]
        if self.simulate:
            shake_procedure_xml("<BTIProcedure><StepList><ReadStep/></StepList></BTIProcedure>",
                                seconds, mode, displacement_mm, orbital_speed)  # same checks as live
            self._log('info', f"SIMULATION: shake {seconds} s ({mode}) on {plate_type}")
            return
        experiment = self.biotek.new_experiment(base)
        if not experiment:
            raise RuntimeError(f"Gen5 could not open the shake base protocol {base}")
        plate = experiment.plates.add()
        if not plate:
            raise RuntimeError("Gen5 could not add a plate for the shake")
        xml = shake_procedure_xml(plate.get_procedure(), seconds, mode, displacement_mm, orbital_speed)
        try:  # call Gen5 directly: the driver's set_procedure logs errors and carries on
            plate._invoke_method("SetProcedure", xml)
        except Exception as error:
            raise RuntimeError(f"Gen5 refused the shake settings: {error}") from error
        got = shake_seconds_in(plate.get_procedure())
        if got is None or abs(got - float(seconds)) > 0.001:
            raise RuntimeError(f"Gen5 reports a {got} s shake, not the {seconds} s asked for")
        self._log('info', f"Shaking {seconds} s ({mode}) on {plate_type}, then a discarded whole-plate read")
        plate.keep_plate_in_after_read()
        self.monitor_plate_read(plate)

    def well_index_to_label(self, index, nums_per_letter):
        """
        Convert well index to standard plate notation.
        
        Converts 0-based well indices to standard plate labels (A1, A2, B1, etc.)
        
        Args:
            index (int): 0-based well index (0 = A1, 1 = A2, 12 = B1, etc.)
            nums_per_letter (int): Wells per row (12 for 96-well, 8 for 48-well)
            
        Returns:
            str: Well label in standard format (e.g., 'A1', 'B12', 'H8')
            
        Example:
            >>> well_index_to_label(0, 12)   # First well of 96-well plate
            'A1'
            >>> well_index_to_label(13, 12)  # Second row, second well
            'B2'
        """
        row = string.ascii_uppercase[index // nums_per_letter]  # Get row letter (A-H)
        col = (index % nums_per_letter) + 1  # Get column number (1-12)
        return f"{row}{col}"

    def group_wells(self, indices, plate_type):
        """
        Group well indices for efficient sequential reading.
        
        Groups wells into contiguous sequences that can be read together,
        respecting plate layout constraints. Avoids reading across row boundaries
        which could cause issues with the plate reader's partial plate functionality.
        
        Args:
            indices (list): List of 0-based well indices to group
            plate_type (str): Plate format - "96 WELL PLATE", "48 WELL PLATE", or "24 WELL PLATE"
            
        Returns:
            list: List of well groups, where each group is a list of well labels
                Example: [['A1', 'A2', 'A3'], ['A5', 'A6'], ['B1']]
                
        Note:
            Wells are grouped into contiguous sequences within the same row.
            This prevents reading across row boundaries which could cause
            issues with the Biotek's partial plate reading functionality.
        """
        indices = sorted(indices)  # Ensure sorted order for proper grouping
        grouped = []
        current_group = []

        self._log('debug', f"Grouping wells for plate type: {plate_type}")

        # Determine wells per row based on plate type
        if plate_type == "96 WELL PLATE" or plate_type == "96 QUARTZ LID":
            nums_per_letter = 12  # A1-A12, B1-B12, etc.
        elif plate_type == "48 WELL PLATE":
            nums_per_letter = 8   # A1-A8, B1-B8, etc.
        elif plate_type == "24 WELL PLATE":
            nums_per_letter = 6   # A1-A6, B1-B6, etc.
        else:
            self._log('error', f"Unsupported plate type: {plate_type}")
            raise ValueError(f"Unsupported plate type: {plate_type}")
        
        # Group contiguous wells within same row
        for i in range(len(indices)):
            if not current_group:
                # Start new group
                current_group.append(indices[i])
            else:
                prev = current_group[-1]
                # Check if current well is contiguous and in same row
                if indices[i] == prev + 1 and (indices[i] % nums_per_letter != 0):
                    current_group.append(indices[i])
                else:
                    # End current group and start new one
                    grouped.append([self.well_index_to_label(idx, nums_per_letter) for idx in current_group])
                    current_group = [indices[i]]
        
        # Add final group if it exists
        if current_group:
            grouped.append([self.well_index_to_label(idx, nums_per_letter) for idx in current_group])
        
        return grouped
