function PlotGrandAverages_Python
	
    %folder containing processed data
	tDBNm = 'ERP_230828_65_AvgRef_PY';

    %Rejected Participants
    unwantedFolders = {'.', '..'};
	
	% Caution! xlswrite inserts into whatever occupies the destination sheet
	fWriteSummaryTable = @(x) xlswrite( 'LRPSummary_230828_65_AvgRef_PY_All.xlsx', x);
	tIs32ChanLayout = true;
    
% 	tIsCorInc = false; % e.g. true when using bin descriptor file containing correct/incorrect trials, e.g. "MMMBinDescFile_CorInc.txt"
	ForEach = @(x,f) cellfun( f, x, 'uniformoutput', false );
	RepCat = @(a,b) cellfun( @(x,y) [ repmat({x},size(y,1),1) y ], a, b, 'uniformoutput', false );

	tPrjPNm = pwd; % the Project Path Name
    tERPDBPNm = fullfile( tPrjPNm, tDBNm ); % the ERP DataBase PathName
	tD = dir( tERPDBPNm ); % directory contents as a data structure
	% start building collection of Session Path Names for subdirs
	gSsnIDs = { tD.name }'; % gather the name field values into cell array
	% get all the names for folders that aren't "." or ".."
	tNotDotLSS = [tD.isdir]' & cellfun( @(x) ~all( x == '.' ), gSsnIDs ); % a logical subscript that exclude the folders, "." and ".."
	gSsnIDs = gSsnIDs( tNotDotLSS );
    gSsnIDs = setdiff(gSsnIDs,unwantedFolders); % excludes any rejected participants from grand average
    tSsnPNms = fullfiles( tERPDBPNm, gSsnIDs );
	tNSsn = numel( tSsnPNms );

	gMtg = []; InitMontage;
	gTM = {};  % the topo map

	tSsnBinData = ForEach( tSsnPNms, @GetERPBinData );
	tGrpMeanBinData = mean( cat( 4, tSsnBinData{:} ), 4 );
	gD = ForEach( tSsnPNms, @GetERPBinData ); % { NSsn-by-1 of [ NCh-by-NSamp-by-NBinCat ] }
	fMeanOfSelectedSsns = @(aSS) mean( cat( 4, gD{aSS} ), 4 ); % [ NCh-by-NSamp-by-NBinCat ]
	gSsnSS = 1:tNSsn; 

	% get some ERP metadata from the first session in the batch
	gERPMD = load( fullfile( tSsnPNms{1}, strcat(gSsnIDs{1},'.mat') ), 'times', 'bindescr' );
% 	gSnsrLs = sort(gSnsrLs(:,2));
	gBinSS = 1:numel( gERPMD.bindescr );

	gFH = figure( 'tag', 'PlotGrandAverages_Python_Fig', 'name', 'PlotGrandAverages_Python', 'toolbar', 'figure', 'numbertitle', 'off' );
	gAxH = axes;
	gSnsrNm = 'Cz';
	gSnsrLs = [ {gMtg.labels}'; {'All'} ];
	gYScF = 10;
	uicontrol( 'style', 'popup', 'tag', 'SensorPopup', 'string', gSnsrLs, ...
		'value', find( ismember( gSnsrLs, {gSnsrNm} ), 1 ), 'callback', @Sensor_CB, 'pos', [ 20 20 60 20 ] );
	uicontrol( 'style', 'popup', 'tag', 'Subjects', 'string', gSsnIDs, ...
		'value', 1, 'callback', @Subjects_CB, 'pos', [ 20 45 60 20 ] );
	uicontrol( 'tag', 'SbjFilt', 'string', 'SbjFilt', 'callback', @SbjFilt_CB, 'pos', [ 90 45 60 20 ] );
	uicontrol( 'tag', 'Bins', 'string', 'Bins', 'callback', @Bins_CB, 'pos', [ 20 70 60 20 ] );
	uicontrol( 'tag', 'SummaryTable', 'string', 'SummaryTable', 'callback', @SummaryTable_CB, 'pos', [ 20 95 80 20 ] );
	
	uicontrol( 'string', 'v', 'callback', @IncYScF, 'pos', [ 85 20 20 20 ] );
	uicontrol( 'string', '^', 'callback', @DecYScF, 'pos', [ 110 20 20 20 ] );
	function IncYScF(~,~), gYScF = gYScF * 1.5; RePlot; end
	function DecYScF(~,~), gYScF = gYScF * 0.75; RePlot; end

	gLHs = [];

	RePlot;
	
	function RePlot
		
		if ~isempty( gLHs ), delete( gLHs ); end
        
%         Colors and line styles for SYN
        tLO = mod( gBinSS - 1, 6 ) + 1; % line order (for selecting color and style)
		tLCO = { [0 0 0] [0 0 0] [1 0 0] [1 0 0] [0 0 1] [0 0 1] }; % line color order
		tLCO = tLCO( tLO );
		tLSO = { '-'; '--'; '-'; '--'; '-'; '--'}; % line style order
		tLSO = tLSO( tLO );

		if numel(gSsnSS) > 1
			tDY = fMeanOfSelectedSsns( gSsnSS );
			tTitle = [ 'Group Mean, n = ' num2str( numel( gSsnSS ) ) ', Sensor ' gSnsrNm ];
		else
			tDY = gD{ gSsnSS };
			tTitle = [ gSsnIDs{ gSsnSS } ', Sensor ' gSnsrNm ];
		end
		if ~strcmp( gSnsrNm, 'All' ) % i.e., an individual channel plot
			cla( gAxH );
			set( gca, 'ydir', 'reverse' );
% 			set( gca, 'ydir', 'reverse', 'colororder', tLCO(tLO,:), 'linestyleorder', tLSO(tLO) );
			gLHs = line( gERPMD.times, squeeze( tDY( ismember( gSnsrLs, gSnsrNm ), :, gBinSS ) ), ...
				'linewidth', 2.0 );
			[ gLHs.LineStyle ] = deal( tLSO{:} );
			[ gLHs.Color ] = deal( tLCO{:} );
			legend( gERPMD.bindescr( gBinSS ) );
			title( tTitle );
			% ylim( [ -5 7 ] );
			line( gERPMD.times([1 end]), [0 0], 'color', [0 0 0] );
			axis auto;
		else % the full montage plot
			tX = gERPMD.times;
			tXScF = 1.5e3;
			cla( gAxH );
			set( gca, 'ydir', 'reverse' );
			tNCh = numel( gMtg );
			for i = 1:tNCh+1
				
				if i > tNCh, tChLab = 'ScB'; else, tChLab = gMtg(i).labels; end
				[ tXO, tYO ] = tTopoChartXYLocs64( tChLab );
				[ tXO, tYO ] = deal( tXO*tXScF, tYO*gYScF );
				fLine = @(x,y) line( x+tXO, y+tYO, 'color', [0 0 0] , 'linewidth', 1.5 );
				
                % Plot ERP lines
				if i <= tNCh
					tY = squeeze( tDY( i, :, gBinSS ) );
					gLHs = fLine( tX, tY ); %line( tX + tOff(i,1) * tXScF, tY + tOff(i,2) * gYScF );
					[ gLHs.LineStyle ] = deal( tLSO{:} );
					[ gLHs.Color ] = deal( tLCO{:} );
					text( -150+tXO, 0+tYO, tChLab, 'HorizontalAlignment', 'right' );
                end
				
                % Plot all axes
				tXB = gERPMD.times(1);
				tXE = gERPMD.times(end);
				tXTVs = -100:100:1200;
				tXs = [ [ tXB 0 tXTVs; tXE 0 tXTVs ] [ -30 -30; 30 30 ] ];
				tYs = [ [ 0 3; 0 -3 ] [ 0.2; -0.2 ] * ones(size(tXTVs)) [ 3 -3; 3 -3 ] ];
				fLine( tXs, tYs );
				
                % Insert scale text
				if i > tNCh
					text( -70+tXO, -3+tYO, '-3uV', 'HorizontalAlignment', 'right' );
					tLX = [ 300 600 900 1200 1480 ] + tXO;
					tLY = -0.3 * ones(size(tLX)) + 1+tYO;
					tLS = { '300' '600' '900' '1200' 'msec' };
					text( tLX, tLY, tLS, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top' );
				end
				
			end
			
% 			text( tOff(:,1) * tXScF, (tOff(:,2)-0.25) * gYScF, {gMtg.labels}' );
			title( [ 'Group Mean, n = ' num2str( tNSsn ) ', All Sensors' ] );
			axis tight;
			fZOut = @(x) 1.1 * (x - mean(x)) + mean(x);
			xlim( fZOut( xlim ) );
			ylim( fZOut( ylim ) );
		end
		xlabel( 'Time (msec)' );
		ylabel( 'Scalp potential (uV)' );
	end

	function rBD = GetERPBinData(aSsnPNm)
        [SubjFolder, SubjNm] = fileparts(aSsnPNm);
		tERP = load( fullfile( aSsnPNm, strcat(SubjNm,'.mat') ), 'bindata' );
		rBD = tERP.bindata( GetERPNotRefSS(aSsnPNm), :, : ); % [ NCh-by-NSamp-by-NBinCat ]
	end

	function Subjects_CB(o,~)
% 		tSsnSS = listdlg( 'liststring', gSsnIDs, 'initialvalue', gSsnSS );
% 		if numel(gSsnSS) ~= numel(tSsnSS) || ~all( ismember( gSsnSS, tSsnSS ) )
% 			gSsnSS = tSsnSS;
% 			RePlot();
% 		end
		
		if numel(gSsnSS) > 1 || gSsnSS ~= o.Value
			gSsnSS = o.Value;
			RePlot();
		end
		
	end
	
	function SbjFilt_CB(~,~)
		tSsnSS = listdlg( 'liststring', gSsnIDs, 'initialvalue', gSsnSS );
		if numel(gSsnSS) ~= numel(tSsnSS) || ~all( ismember( gSsnSS, tSsnSS ) )
			gSsnSS = tSsnSS;
			RePlot();
		end
	end
	
	function Bins_CB(~,~)
		tBinSS = listdlg( 'liststring', gERPMD.bindescr, 'initialvalue', gBinSS );
		if numel(gBinSS) ~= numel(tBinSS) || ~all( ismember( gBinSS, tBinSS ) )
			gBinSS = tBinSS;
			RePlot();
		end
	end
	
	function SummaryTable_CB(~,~)
% 		% Caution! xlswrite inserts into whatever occupies the destination sheet
% 		% fWriteSummaryTable = @(x) xlswrite( 'LRPSummary_MMM_180313.xlsx', x ); % implicitly 'Sheet1'
% 		% fWriteSummaryTable = @(x) xlswrite( 'LRPSummary_MMM_180416.xlsx', x, 'DataSource2' );
% 		fWriteSummaryTable = @(x) xlswrite( 'LRPSummary_IDL1_SYN_190422.xlsx', x, 'DataSourceCorInc' );

		% given gD, { NSsn-by-1 of [ NCh-by-NSamp-by-NBinCat ] }
		
		tT = gERPMD.times; % [ 1-by-NSamp ]
		
		% Now make a function to compute [ {NCh-by-1 of snsr names} { NCh-by-NBinCat of time slice means },
		% given e, [ NCh-by-NSamp-by-NBinCat of category mean scalp potentials ].
		% and s, [ 1-by-NSamp logical ss into tT indicating time slice interval ].
		
		% This function will be applied to each session in gD.		
		
		fMeanP = @(e,s) [ {gMtg.labels}', num2cell( squeeze( mean( e(:,s,:), 2 ) ) ) ];
		
		tN400 = tT>300 & tT<500;
		tN400 = ForEach( gD, @(x) fMeanP( x, tN400 ) ); % 
		tN400 = RepCat( gSsnIDs, tN400 );
		tN400 = cat( 1, tN400{:} );
		
 		tP600 = tT>500 & tT<800;
		tP600 = ForEach( gD, @(x) fMeanP( x, tP600 ) ); % 
		tP600 = RepCat( gSsnIDs, tP600 );
		tP600 = cat( 1, tP600{:} );
		
		tST = RepCat( { 'N400'; 'P600' }, { tN400; tP600 } );
		tST = cat( 1, tST{:} );
		tHdr = [ { 'LRP Component' 'SbjID', 'Sensor' } gERPMD.bindescr ];
		tST = [ tHdr; tST ];
		
		tST = NestColumns( tST, 3 );
		
% 		tNms = ForEach( tST(2:end,4), @deblank ); % 'DVName'
% 		tCNs = regexp( tNms, ' ', 'split' ); % Condition Names { NRow-by-1 of { 1-by-(2 or 3) } }
% 		
% 		if tIsCorInc
% 			tST = [ tST [ { 'Conditions' 'Grammaticality' 'CorIncAll' }; cat( 1, tCNs{:} ) ] ];
% 		else
% 			tST = [ tST [ { 'Conditions' 'Grammaticality' }; cat( 1, tCNs{:} ) ] ];
% 		end
% 		
% 		tST = [ tST [ { 'Hemisphere' }; ForEach( tST(2:end,3), @GetHemisphere ) ] ];

		assignin( 'base', 'tST', tST );
		
% 		xlswrite( 'LRPSummary_MMM_180313', tST );
		fWriteSummaryTable( tST );
		
		function rHem = GetHemisphere( aSensorLabel )
			switch aSensorLabel(end)
				case { '1' '3' '5' '7' '9' }, rHem = 'Left';
				case { '0' '2' '4' '6' '8' }, rHem = 'Right';
				case 'z', rHem = 'Midline';
				otherwise, 'NotScalp';
			end
		end

	end
	
	function Sensor_CB(o,~)
		gSnsrNm = gSnsrLs{ o.Value };
		RePlot();
	end

	function InitMontage
		% Recordings prior to MMM05 lacked M1, etc. When these are
		% re-referenced to P9 (ch 24) by ProcessSession_MMM), the
		% reference channel is deleted.  Unfortunately, in order to pool
		% with sessions that had all 68 channels, we must delete P9
		% from those as well.  The original channel numbering is kept in
		% EEG/ERP.chanlocs.urchan, so we can apply a little
		% "one-size-fits-all" algorithm to get the same montage from all
		% sessions.
		gMtg = pop_chanedit( [], 'load', { 'ChanLocs36.txt', 'format', { 'labels' '-X' '-Y' 'Z' } } );
%         tMtg32 = { 'C3' 'Cz' 'C4' 'CP1' 'CP2' 'P3' 'Pz' 'P4'};
% 		if tIs32ChanLayout, gMtg = gMtg( ismember( {gMtg.labels}', tMtg32 ) ); end
        
		tMtg32 = { 'Fp1' 'Fp2' 'AF3' 'AF4' 'F7' 'F3' 'Fz' 'F4' 'F8' ...
			'FC5' 'FC1' 'FC2' 'FC6' 'T7' 'C3' 'Cz' 'C4' 'T8' 'CP5' 'CP1' 'CP2' 'CP6' ...
			'P7' 'P3' 'Pz' 'P4' 'P8' 'PO3' 'PO4' 'O1' 'Oz' 'O2' };
		if tIs32ChanLayout, gMtg = gMtg( ismember( {gMtg.labels}', tMtg32 ) ); end
		
	end

	function rSS = GetERPNotRefSS(aSsnPNm)
        [SubjFolder, SubjNm] = fileparts(aSsnPNm);
		% get correct SS regardless of original (64 or 68) montage
		tERP = load( fullfile( aSsnPNm, strcat(SubjNm,'.mat') ), 'chanlocs' );
		[tLSS,tSS] = ismember( [ tERP.chanlocs.urchan ]', [ gMtg.urchan ]' );
		rSS = tSS(tLSS);
	end

	function [ rX, rY ] = tTopoChartXYLocs64( aLs )
		if isempty( gTM )
			gTM = {            
					 '' '' '' 'Fp1' 'Fpz' 'Fp2' '' '' ''
				  '' '' 'AF7' 'AF3' 'Afz' 'AF4' 'AF8' '' ''
				 'F7' 'F5' 'F3' 'F1' 'Fz' 'F2' 'F4' 'F6' 'F8'
			 'FT7' 'FC5' 'FC3' 'FC1' 'FCz' 'FC2' 'FC4' 'FC6' 'FT8'
				 'T7' 'C5' 'C3' 'C1' 'Cz' 'C2' 'C4' 'C6' 'T8'
			 'TP7' 'CP5' 'CP3' 'CP1' 'CPz' 'CP2' 'CP4' 'CP6' 'TP8'
				 'P7' 'P5' 'P3' 'P1' 'Pz' 'P2' 'P4' 'P6' 'P8'
			 'P9' 'PO7' 'PO5' 'PO3' 'POz' 'PO4' 'PO6' 'PO8' 'P10'
					   '' 'ScB' '' 'O1' 'Oz' 'O2' '' '' ''
						 '' '' '' '' 'Iz' '' '' '' ''
				}; % the topo map
		end

		[tLSS,tSS] = ismember( aLs, gTM );
		[ rY, rX ] = ind2sub( size( gTM ), tSS(tLSS) );
		rX = rX - 1;
		rY = rY - 1;
		% figure; line( rX, rY ); text( rX, rY, {t67(tLSS).labels}' );
		
% 		% also, this is kinda spiffy:
% 		load('G:\LO\MMM\MMM11\ERP.mat', 'chanlocs');
% 		t67 = chanlocs;
% 		figure;
% 		plot3( [t67.X]', [t67.Y]', [t67.Z]', 'ks', 'markersize', 75, 'markerfacecolor', [ .9 .9 .9 ] ); axis equal
% 		hold on; text( [t67.X]', [t67.Y]', [t67.Z]', {t67.labels}' );
		
	end

end












