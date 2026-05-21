function ProcessSessionERP_Python_v2( aBiosemiPFNm )

	tIsSkipExisting = true; % when true, only process new or deleted individuals.
    tIsStatusReportOnly = false; % true for debugging which sessions to process
	
    IsExist = @(x) ~isempty( dir( x ) );

    % Import Biosemi file into EEGLab structure
    EEG = pop_readbdf( aBiosemiPFNm, [] ,44 ); % 
	tT = num2cell( mod( [ EEG.urevent.type ], 256 ) );
	[ EEG.urevent.type ] = deal( tT{:} );
	[ EEG.event.type ] = deal( tT{:} );
	tLSS = [ tT{:} ] > 0;
	EEG.urevent = EEG.urevent( tLSS );
	EEG.event = EEG.event( tLSS );
	tURIDs = num2cell( 1:sum(tLSS) );
	[ EEG.event.urevent ] = deal( tURIDs{:} );
	
	% discard non-critical word codes
	tT = [ EEG.urevent.type ];
	tLSS = ~ismember( tT, [ 98 99 ] );
	EEG.urevent = EEG.urevent( tLSS );
	EEG.event = EEG.event( tLSS );
	tURIDs = num2cell( 1:sum(tLSS) );
	[ EEG.event.urevent ] = deal( tURIDs{:} );
	
	
% 	% make stimulus event type values response-contingent
% 	tT = [ EEG.urevent.type ];
% 	tLSS = ismember( tT, [ 100 200 ] );
% 	tR = find( tLSS );
% 	tS = find( ~tLSS );
% 	for i = tS
% 		tRT = 2; % assume incorrect if somehow missing
% 		tNextRSS = find( tR > i, 1 );
% 		if ~isempty( tNextRSS )
% 			tRT = tT( tR( tNextRSS ) );
% 		end
% 		EEG.urevent(i).type = tT(i) + 10 * tRT;
% 		EEG.event(i).type = tT(i) + 10 * tRT;
% 	end
	

    % Create EVENTLIST with boundaries    
	EEG  = pop_creabasiceventlist( EEG , 'BoundaryNumeric', { -99 }, 'BoundaryString', { 'boundary' } );

    % Name of folder where data is saved to with condition
    tDBNm = 'ERP_230828_65_AvgRef_PY';

    % Name of bin descriptor file and output for EVENTLIST    
    tBinDscrFNm = 'PY_BinDesc.txt';
	tEvLstFNm = 'EvList_PY.txt';    
    
    % Locations where to find bin descriptor file and store participant data
    [ tRecordingPNm, tSbjNm ] = fileparts( aBiosemiPFNm );
    tPrjPNm = fileparts( tRecordingPNm );
	tBinDscrPFNm = fullfile( tPrjPNm, tBinDscrFNm );
    tERPDBPNm = fullfile( tPrjPNm, tDBNm, tSbjNm ); % ERP database path name
	tEvLstPFNm = fullfile( tERPDBPNm, tEvLstFNm );
    
    % The status report...
    if IsExist( tERPDBPNm ) && tIsSkipExisting
        disp( [ tSbjNm ' exists, skipping...' ] );
        return;
    end
    disp( [ tSbjNm ' is new, processing...' ] );
    
    if tIsStatusReportOnly, return; end
    
    % Process the continuous EEG data
    IfMkDir( tERPDBPNm );

    % Bin all the data in the EEG and output to .txt file
	EEG = pop_binlister( EEG, 'BDF', tBinDscrPFNm, 'SendEL2', 'EEG', 'ExportEL', tEvLstPFNm );
	
    % Run a 0.1-30 Hz bandpass on the data
    EEG = pop_basicfilter( EEG,  1:EEG.nbchan, 'Cutoff', [ 0.1 30], 'Design', 'butter', 'Filter', 'bandpass', 'Order',  4, 'RemoveDC', 'on' ); 

    
    % Identify channel labels and coordinates
	tChanLocFNm = 'ChanLocs36.txt';
    tChanLocPFNm = fullfile( fileparts( mfilename( 'fullpath' ) ), 'ChanMaps', tChanLocFNm );
	assignin( 'base', 'EEG', EEG );
    EEG = pop_select( EEG, 'nochannel', 37:43 );
	EEG = pop_chanedit( EEG, 'load', { tChanLocPFNm, 'format', { 'labels' '-X' '-Y' 'Z' } } );
	
	% Rereference to average of mastoids
    tRefChan = [33 34];
	EEG = pop_reref( EEG, tRefChan );

    % Save EEG to a .set file for futher ERP processing    
	save( fullfile( tERPDBPNm, 'EEG.mat' ), '-struct', 'EEG' );
    %save( fullfile( tERPDBPNm, 'EEG.set' ), '-struct', 'EEG' );
    %pop_saveset( EEG, 'filename', fullfile( tERPDBPNm, strcat(tSbjNm, '_preICA') ), 'savemode', 'onefile' );
    
    % Extract epochs from 100ms before to 1205ms after the onset of codes
    % ERP corrected to pre-stimulus baseline
    ERP = pop_epochbin( EEG , [-100.0  1205.0],  'pre');

	% Now check for artifacts in the epochs:
    % Set channel indices for artifact rejection ROIs
    fChSS = @(x) find( ismember( {EEG.chanlocs.labels}', x ) );
	tEyeArtChans = fChSS( { 'LIO' 'ROC' } ); % for detecting blinks/other eye movements
	tAnlyChan = fChSS( { 'Cz' } );
	tCentroParietalChans = fChSS( { 'C3' 'Cz' 'C4' 'CP1' 'CP2' 'P3' 'Pz' 'P4' } );
    
    % First check each epoch in specfied "Channel" for peak-to-peak above
    % threshold in sliding time window.
 	ERP  = pop_artmwppth( ERP , 'Channel', tAnlyChan, 'Flag', 2, 'Threshold',  100, 'Twindow', [ -100 1200], 'Windowsize',  200, 'Windowstep',  100 ); 
    ERP  = pop_artmwppth( ERP , 'Channel', tEyeArtChans, 'Flag', 3, 'Threshold',  100, 'Twindow', [ -100 1200], 'Windowsize',  200, 'Windowstep',  100 ); 
	
    % Second step of artifact detection screens scalp channels for extreme
    % values (e.g., drive, huge alpha).
    ERP  = pop_artextval( ERP , 'Channel',  tCentroParietalChans, 'Flag', 4, 'Threshold', [ -65 65], 'Twindow', [ -100 1200] ); 
    
    % Saves the EEG set with bad epochs marked for later manual inspection
    ERP = pop_saveset( ERP, 'filename', fullfile( tERPDBPNm, strcat(tSbjNm, '_ArtRej') ), 'savemode', 'onefile' );
	
    % Outputs EVENTLIST with artifact rejected trials flagged to EEG folder
    ERP = pop_binlister( ERP, 'BDF', tBinDscrFNm, 'SendEL2', 'EEG', 'ExportEL', fullfile(tERPDBPNm, 'EvList_PY_ArtRej.txt' ));
	save( fullfile( tERPDBPNm, 'ERP_Trials.mat' ), '-struct', 'ERP' );
    
    % Save the artifact detection summary file as a text file
    ERP = pop_summary_AR_eeg_detection(ERP, fullfile(tERPDBPNm, strcat(tSbjNm, '_ArtRej.txt')));

    % Average across good trials within bins to create ERPs
    ERP = pop_averager(ERP , 'Criterion', 'good', 'ExcludeBoundary', 'on', 'SEM', 'on' );

    % Save the output ERP file
    ERP = pop_savemyerp(ERP, ...
        'erpname', tSbjNm, ...
        'filename', fullfile(tERPDBPNm, [ tSbjNm '.erp']));
	
	save( fullfile(tERPDBPNm, tSbjNm), '-struct', 'ERP' );
    
end
















