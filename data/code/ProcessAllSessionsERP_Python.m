% Run ProcessSessionERP_Python() on all (or pending) biosemi data files

% Before running this, be sure to check settings of the following variables
% in ProcessSessionERP_Python():
% 
%     tIsSkipExisting = ...; % when true, only process new or deleted individuals.
%     tStatusReportOnly = ...;
%     tDBNm = '...'; % database name, i.e. the destination subdir for processed data.

ForEach = @(x,f) cellfun( f, x, 'uniformoutput', false );

tPrjPNm = pwd; % Project Path Name
tRecordingsPNm = fullfile( tPrjPNm, 'Recordings' );
% get directory listings for each .bdf as a data structure array:
tD = dir( fullfile( tRecordingsPNm, '*.bdf' ) );
tSsnPNms = fullfiles( tRecordingsPNm, { tD.name }' ); % gather the name field values into cell array
% tLSS = ~cellfun( @isempty, regexp( tSsnPNms, '(S1|S2)' ) );
% tSsnPNms = tSsnPNms( tLSS );

for i = 1:numel( tSsnPNms )
	try
		ProcessSessionERP_Python( tSsnPNms{i} );
	catch tME
		[ ~, tSbjID ] = fileparts( tSsnPNms{i} );
		assignin( 'base', matlab.lang.makeValidName( tSbjID ), tME );
	end
end

% Note that the variable tERPDBPNm in ProcessSessionERP_Python() will hold the
% name of the dir that's being created and used as a test for skipping.
% So, if that dir exists, you can delete/rename it to coerce re-processing
