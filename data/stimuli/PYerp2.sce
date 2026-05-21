/* PYerp2.sce
Sentence/word sequence anomaly-ERPs using Python code statements.
*/

# For ERP recording, search/toggle lines commented by "# ERP TRIGGER"

scenario = "PYerp2";

active_buttons = 2;
button_codes = 1,2;

write_codes = true; # ERP TRIGGER
pulse_width = 100;

$tPicBackColLum = 0;
default_background_color = $tPicBackColLum,$tPicBackColLum,$tPicBackColLum;

# reset screen units to deg of visual angle, where 1 deg = 1 cm
# external monitor in MP's office
#screen_width = 1680;
#screen_height = 1050;
# MP's laptop
screen_width = 1280;
screen_height = 1024;

screen_bit_depth = 32;
screen_distance = 57.1; # cm
screen_width_distance = 52.0; #47.3; # cm
screen_height_distance = 42.6; #29.6; # cm

begin;

# declarations of objects to be used
# default picture; blank inter-stimulus interval (ISI) between words
picture {
	default_code = "ISI";
} default;

# fixation picture; inter-trial interval (ITI) between sentences
picture {
	default_code = "Fixation";
   text { caption = "+"; font_size = 2.0; font_color = 255,0,0; }; x = 0.0; y = 0.0;
} tFixPic;

# text objects for words in each sentence
$tMaxWords = 15;
array {
   LOOP $i $tMaxWords;
   text { caption = "Word"; font_size = 1.0; font = "consolas"; };
   ENDLOOP;
} tWords;

# picture objects for each word object above
array {
   LOOP $i $tMaxWords;
   picture {};
   ENDLOOP;
} tWordPics;

# Build array of sentence trials, one for each length
array {
	LOOP $iTrial $tMaxWords;
		trial { # Sentence sequence
			trial_type = fixed;
			# for each word, create a stimulus_event
			LOOP $iWord '$iTrial + 1';
				nothing {}; # will be swapped out for picture
			ENDLOOP;
		};
	ENDLOOP;
} tTrials;

# fixation trial
trial {
	trial_type = fixed;
	picture tFixPic;
} tTrialFix;

# break trial
trial {
	trial_type = first_response;
	picture {
		default_code = "Break";
		text { caption = "Paused...Wait until instructed to\ncontinue experiment."; font_size = 1.0; font_color = 255,0,0; }; x = 0.0; y = 0.0;
	};
	duration = response;
} tTrialBreak;

# global variable assignment prelude trial
trial { nothing {}; } tTrialPrelude;

# instruction trial
trial {
	trial_type = first_response;
	picture {
		default_code = "Instructions";
		text { caption = "First line\nSecond line"; font_size = 1.0; font_color = 255,0,0; }; x = 0.0; y = 0.0;
	};
	duration = response;
} tTrialInstr;

# idling trial
trial {
	trial_type = first_response;
	picture {
		default_code = "Idle";
		text { caption = "READY?"; font_size = 1.0; font_color = 255,0,0; }; x = 0.0; y = 0.0;
	};
	duration = response;
} tTrialIdle;

trial { nothing {}; } tYesNoTrl;

begin_pcl;

array<string> tListFNms[4] = 
	{ "Stimuli_v4_List1", "Stimuli_v4_List2", "Stimuli_v4_List3", "Stimuli_v4_List4"}; # stimulus list file names
preset int tListNumber_1_or_2_3_4 = 1;

preset bool tYesOnLeft = true;
double Video_Frame_Rate_Hz = 60.0; # need user input for this; can't be auto-detected
double Duration_Word_MSec = 700.0; # duration of words double msec, to be converted to int frames
double Duration_ISI_MSec = 200.0; # duration of interval between words; double msec, to be converted to int frames
double Duration_ITI_MSec = 1000.0; # duration of interval after sentence; double msec, to be converted to int frames
int TrialsPerBreak = 40;
preset int StartOnTrialNum = 1;

int tNPTs = 3; # Number of practice trials

logfile.add_event_entry( tListFNms[ tListNumber_1_or_2_3_4 ] );
logfile.add_event_entry( "YesOnLeft_" + string( tYesOnLeft ) );
logfile.add_event_entry( "StartOnTrial_" + string( StartOnTrialNum ) );

# now convert to integer durations that will ensure accurate frame timing
# convert to frames, round off, subtract half a frame, convert back to msec, then trunc to int
double tFrPerSec = Video_Frame_Rate_Hz; # alias for more compact code
int tDurWord = int( ( round( Duration_Word_MSec / 1000.0 * 60.0, 0 ) - 0.5 ) / 60.0 * 1000.0 );
int tDurISI = int( ( round( Duration_ISI_MSec / 1000.0 * tFrPerSec, 0 ) - 0.5 ) / tFrPerSec * 1000.0 );
int tDeltaTWordPlusISI = 
	int( ( round( ( Duration_Word_MSec + Duration_ISI_MSec ) / 1000.0 * tFrPerSec, 0 ) - 0.5 ) / tFrPerSec * 1000.0 );
int tDurITI = int( ( round( Duration_ITI_MSec / 1000.0 * tFrPerSec, 0 ) - 0.5 ) / tFrPerSec * 1000.0 );


# assemble parts and initialize timing of word sequences
# in each trial of different-length sentences
int tMaxWords = tWords.count();
int tDeltaT;
loop int iTrial = 1 until iTrial > tMaxWords begin
	tWordPics[ iTrial ].add_part( tWords[ iTrial ], 0.0, 0.0 );
	loop int iWord = 1 until iWord > iTrial begin
		tTrials[ iTrial ].get_stimulus_event( iWord ).set_stimulus( tWordPics[ iWord ] );
		tTrials[ iTrial ].get_stimulus_event( iWord ).set_duration( tDurWord );
#		tTrials[ iTrial ].get_stimulus_event( iWord ).set_duration( response );
		if iWord == 1 then tDeltaT = tDurISI; else tDeltaT = tDeltaTWordPlusISI; end;
		tTrials[ iTrial ].get_stimulus_event( iWord ).set_deltat( tDeltaT );
		iWord = iWord + 1;
	end;
	iTrial = iTrial + 1;
end;

tTrialFix.get_stimulus_event( 1 ).set_duration( tDurITI );
tTrialFix.set_duration( tDurITI );
tTrialFix.set_start_delay( tDurISI );

# file input of sentence list
input_file tIF = new input_file;
tIF.open( stimulus_directory + tListFNms[ tListNumber_1_or_2_3_4 ] + ".txt" );
#tIF.open( stimulus_directory + "IDL2\\" + tListFNm + ".txt" );
#tIF.open( stimulus_directory + "List1L.txt" ); # this can be used insted to force explicit file for testing
array<string> tNWords[0]; # number of words in sentence
array<string> tPoCW[0]; # position of critical word
array<string> tPrelude[0]; # global variable assignment prelude
array<string> tSentences[0]; # token-by-token statement
array<string> port_codes[0]; # token-by-token statement
loop until tIF.end_of_file() || !tIF.last_succeeded() begin
   tNWords.add( tIF.get_line() );
   tPoCW.add( tIF.get_line() );
   tPrelude.add( tIF.get_line() );
   tSentences.add( tIF.get_line() );
	port_codes.add( tIF.get_line() );
end;
if !tIF.last_succeeded() then
   exit( "Error while reading List txt file! (Is is open in another application?)" );
end;
tIF.close();
int tNTrials = tSentences.count();


array<string> tSentArr[0];
array<string> tWordArr[0];

tTrialInstr.set_type( first_response );
picture tTrlInstPic = new picture;
tTrialInstr.get_stimulus_event(1).set_stimulus( tTrlInstPic );
text tTrlInstTex = new text; tTrlInstTex.set_caption( "---" ); tTrlInstTex.set_font_size( 1.0 ); tTrlInstTex.redraw(); tTrlInstPic.add_part( tTrlInstTex, 0.0, 0.0 );

tTrialPrelude.set_type( first_response );
tTrialPrelude.set_duration( 15000 );
picture tTrlPrePic = new picture;
tTrialPrelude.get_stimulus_event(1).set_stimulus( tTrlPrePic );
text tTrlPreTex = new text; tTrlPreTex.set_caption( "---" ); tTrlPreTex.set_font( "consolas" ); tTrlPreTex.set_font_size( 1.0 ); tTrlPreTex.redraw(); tTrlPrePic.add_part( tTrlPreTex, 0.0, 0.0 );

tYesNoTrl.set_type( first_response );
tYesNoTrl.set_duration( forever );
picture tYesNoPic = new picture;
tYesNoTrl.get_stimulus_event(1).set_stimulus( tYesNoPic );

text tFix = new text; tFix.set_caption( "+" ); tFix.set_font_color( rgb_color(255,0,0) ); tFix.set_font_size( 2.0 ); tFix.redraw(); tYesNoPic.add_part( tFix, 0.0, 0.0 );
text tLeft = new text; tLeft.set_font_size( 1.3 ); tLeft.set_font_color( rgb_color(255,0,0) ); tYesNoPic.add_part( tLeft, -3.0, 0.0 );
text tRight = new text; tRight.set_font_size( 1.3 ); tRight.set_font_color( rgb_color(255,0,0) ); tYesNoPic.add_part( tRight, 3.0, 0.0 );
array< int > tButtCodes[2];
if tYesOnLeft then
	tLeft.set_caption( "YES" ); tRight.set_caption( "NO" );
	tButtCodes = { 100, 200 };
else
	tLeft.set_caption( "NO" ); tRight.set_caption( "YES" );
	tButtCodes = { 200, 100 };
end;
tLeft.redraw(); tRight.redraw();
response_manager.set_button_codes( tButtCodes );

loop until clock.time() >= 0 begin end; # cf. NBS forum search: "Negative times reported"

array<string> tInstrFNms[4] = 
	{ "Instr1", "Instr2", "Instr3", "Instr4", "Instr5" }; # instruction file names
loop int iInstr = 1 until iInstr > tInstrFNms.count() begin
	tIF.open( stimulus_directory + tInstrFNms[ iInstr ] + ".txt" );
	string InstrStr;
	loop until tIF.end_of_file() || !tIF.last_succeeded() begin
		InstrStr.append( tIF.get_line() + "\n" );
	end;
	tTrlInstTex.set_caption( InstrStr );
	tIF.close();
	
	
	tTrlInstTex.redraw();
	tTrialInstr.present();
	iInstr = iInstr + 1;
end;

# Stimulus sequence loop
int tWordCode;
trial tYesNo;
loop int iTrial = StartOnTrialNum until iTrial > tNTrials begin

#	if iTrial == StartOnTrialNum || iTrial == 4 || ( iTrial - 1 ) % TrialsPerBreak == 0 then
	if iTrial == StartOnTrialNum || iTrial == tNPTs + 1 || (iTrial - (1 + tNPTs)) % TrialsPerBreak == 0 then
		tTrialBreak.present();
	end;
	
	if iTrial == StartOnTrialNum then # ActiView can be configured to start recording (if it hasn't already) when it receives this trigger
		wait_interval( 500 );
		output_port_manager.get_port(1).send_code( 255 );  # ERP TRIGGER
		wait_interval( 500 );
	end;
	
	# configure parameters for this trial
	tTrlPreTex.set_caption( tPrelude[iTrial] );
	tTrlPreTex.redraw();
	
	tSentences[ iTrial ].split( " ", tSentArr );
	loop int iWord = 1 until iWord > int(tNWords[ iTrial ]) begin
		tWords[ iWord ].set_caption( tSentArr[ iWord ] );
		tWords[ iWord ].redraw();
		string tEC = tSentArr[ iWord ];
		int tPC = 99;
		if iWord == int(tPoCW[ iTrial ]) then tPC = int(port_codes[ iTrial ]); end;
		if iWord == int(tPoCW[ iTrial ])+1 then tPC = int(port_codes[ iTrial ])+1; end;
		if iWord == int(tPoCW[ iTrial ])+2 then tPC = int(port_codes[ iTrial ])+2; end;
		tTrials[ int(tNWords[ iTrial ]) ].get_stimulus_event( iWord ).set_port_code( tPC ); # ERP TRIGGER
		if tPC != 99 then # it's a critical word
			tEC = tEC + "_" + string( tPC );
		end;
		tTrials[ int(tNWords[ iTrial ]) ].get_stimulus_event( iWord ).set_event_code( tEC );
		
		iWord = iWord + 1;
	end;
	

	# present trials
	tTrialIdle.present();
	tTrialFix.present();
	tTrialPrelude.present();
	tTrialFix.present();
	tTrials[ int(tNWords[ iTrial ]) ].present();
	term.print( "End of trial " + string( iTrial ) + "\n" );
	tTrialFix.present();
	tYesNoTrl.present();
	
#	logfile.add_event_entry( string( tButtCodes[ response_manager.last_response() ] ) ); # for testing
	
	iTrial = iTrial + 1;
end;

