{
	"patcher" : 	{
		"fileversion" : 1,
		"appversion" : 		{
			"major" : 8,
			"minor" : 5,
			"revision" : 7,
			"architecture" : "x64",
			"modernui" : 1
		}
,
		"classnamespace" : "box",
		"rect" : [ 669.0, 292.0, 641.0, 694.0 ],
		"bglocked" : 0,
		"openinpresentation" : 1,
		"default_fontsize" : 14.0,
		"default_fontface" : 0,
		"default_fontname" : "PT Mono",
		"gridonopen" : 1,
		"gridsize" : [ 15.0, 15.0 ],
		"gridsnaponopen" : 1,
		"objectsnaponopen" : 1,
		"statusbarvisible" : 2,
		"toolbarvisible" : 1,
		"lefttoolbarpinned" : 0,
		"toptoolbarpinned" : 0,
		"righttoolbarpinned" : 0,
		"bottomtoolbarpinned" : 0,
		"toolbars_unpinned_last_save" : 0,
		"tallnewobj" : 0,
		"boxanimatetime" : 200,
		"enablehscroll" : 1,
		"enablevscroll" : 1,
		"devicewidth" : 0.0,
		"description" : "",
		"digest" : "",
		"tags" : "",
		"style" : "vi_+",
		"subpatcher_template" : "color-temp",
		"assistshowspatchername" : 0,
		"boxes" : [ 			{
				"box" : 				{
					"alpha" : 0.2,
					"autofit" : 1,
					"forceaspect" : 1,
					"id" : "obj-8",
					"maxclass" : "fpic",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "jit_matrix" ],
					"patching_rect" : [ 473.0, 403.859795795037144, 100.0, 100.0 ],
					"pic" : "/Users/weiluge/vampnet/unloop/max/media/black-cat-playing-an-instrument.png",
					"presentation" : 1,
					"presentation_rect" : [ 37.711711704730988, 210.661137837630008, 100.0, 100.0 ]
				}

			}
, 			{
				"box" : 				{
					"alpha" : 0.2,
					"autofit" : 1,
					"forceaspect" : 1,
					"id" : "obj-5",
					"maxclass" : "fpic",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "jit_matrix" ],
					"patching_rect" : [ 248.5, 397.062588916375034, 100.0, 100.0 ],
					"pic" : "/Users/weiluge/vampnet/unloop/max/media/black-cat-playing-a-contrabass.png",
					"presentation" : 1,
					"presentation_rect" : [ 37.711711704730988, 344.647215439723027, 100.0, 100.0 ]
				}

			}
, 			{
				"box" : 				{
					"alpha" : 0.2,
					"autofit" : 1,
					"forceaspect" : 1,
					"id" : "obj-1",
					"maxclass" : "fpic",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "jit_matrix" ],
					"patching_rect" : [ 35.0, 403.859795795037144, 100.0, 100.0 ],
					"pic" : "/Users/weiluge/vampnet/unloop/max/media/black-cat-playing-a-violin.png",
					"presentation" : 1,
					"presentation_rect" : [ 37.711711704730988, 92.367465243889683, 100.0, 100.0 ]
				}

			}
, 			{
				"box" : 				{
					"comment" : "",
					"id" : "obj-9",
					"index" : 0,
					"maxclass" : "outlet",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 108.0, 637.0, 30.0, 30.0 ]
				}

			}
, 			{
				"box" : 				{
					"comment" : "",
					"id" : "obj-7",
					"index" : 0,
					"maxclass" : "inlet",
					"numinlets" : 0,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 178.0, 263.0, 30.0, 30.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-6",
					"lastchannelcount" : 0,
					"maxclass" : "live.gain~",
					"numinlets" : 2,
					"numoutlets" : 5,
					"outlettype" : [ "signal", "signal", "", "float", "list" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 804.0, 266.360239118337631, 48.0, 136.0 ],
					"saved_attribute_attributes" : 					{
						"valueof" : 						{
							"parameter_longname" : "live.gain~",
							"parameter_mmax" : 6.0,
							"parameter_mmin" : -70.0,
							"parameter_shortname" : "live.gain~",
							"parameter_type" : 0,
							"parameter_unitstyle" : 4
						}

					}
,
					"varname" : "live.gain~"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-4",
					"maxclass" : "ezdac~",
					"numinlets" : 2,
					"numoutlets" : 0,
					"patching_rect" : [ 785.25, 482.859795795037144, 45.0, 45.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-2",
					"linecount" : 3,
					"maxclass" : "comment",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 166.0, 42.0, 160.0, 54.0 ],
					"presentation" : 1,
					"presentation_linecount" : 2,
					"presentation_rect" : [ 145.573780953884125, 52.367465243889683, 202.0, 38.0 ],
					"text" : "add file -prefix (vio, cel, contr, all _)"
				}

			}
, 			{
				"box" : 				{
					"decodemode" : 1,
					"id" : "obj-3",
					"legend" : "drop audio here",
					"maxclass" : "live.drop",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 35.0, 11.866698920726776, 140.0, 60.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 37.711711704730988, 450.3333460688591, 143.862069249153137, 48.0 ],
					"saved_attribute_attributes" : 					{
						"textcolor" : 						{
							"expression" : "themecolor.live_control_text_selection_standby"
						}
,
						"valueof" : 						{
							"parameter_invisible" : 1,
							"parameter_longname" : "live.drop",
							"parameter_shortname" : "live.drop",
							"parameter_type" : 4
						}

					}
,
					"textcolor" : [ 0.0, 0.0, 0.0, 0.0 ],
					"varname" : "live.drop"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-14",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 35.0, 81.437155842781067, 59.0, 24.0 ],
					"text" : "FileIO"
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 0.72156862745098, 0.43921568627451, 0.713725490196078, 0.0 ],
					"fontname" : "Comic Sans MS Bold",
					"fontsize" : 24.0,
					"id" : "obj-35",
					"maxclass" : "textbutton",
					"mode" : 1,
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "int" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 35.0, 127.0, 124.95081627368927, 20.437155842781067 ],
					"presentation" : 1,
					"presentation_rect" : [ 21.014322146773338, 22.930309401108616, 115.573780953884125, 27.437155842781067 ],
					"text" : "MUTE",
					"textcolor" : [ 0.545098039215686, 0.643137254901961, 0.647058823529412, 1.0 ],
					"texton" : "Meow !!!",
					"textoncolor" : [ 0.733333333333333, 1.0, 0.094117647058824, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 1.0, 1.0, 1.0, 0.0 ],
					"fontname" : "Comic Sans MS Bold",
					"id" : "obj-34",
					"maxclass" : "textbutton",
					"mode" : 1,
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "int" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 473.0, 211.639953017234802, 50.0, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 31.251350164413452, 190.754366668371063, 50.0, 22.0 ],
					"text" : "Mute",
					"textcolor" : [ 0.545098039215686, 0.643137254901961, 0.647058823529412, 1.0 ],
					"texton" : "Meow",
					"textoncolor" : [ 0.086274509803922, 0.694117647058824, 0.270588235294118, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 1.0, 1.0, 1.0, 0.0 ],
					"fontname" : "Comic Sans MS Bold",
					"id" : "obj-33",
					"maxclass" : "textbutton",
					"mode" : 1,
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "int" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 273.5, 211.639953017234802, 50.0, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 31.251350164413452, 312.661137837630008, 50.0, 22.0 ],
					"text" : "Mute",
					"textcolor" : [ 0.545098039215686, 0.643137254901961, 0.647058823529412, 1.0 ],
					"texton" : "Meow",
					"textoncolor" : [ 0.094117647058824, 0.819607843137255, 1.0, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 1.0, 1.0, 1.0, 0.0 ],
					"fontname" : "Comic Sans MS Bold",
					"id" : "obj-32",
					"maxclass" : "textbutton",
					"mode" : 1,
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "int" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 35.0, 211.639953017234802, 50.0, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 31.251350164413452, 68.367465243889683, 50.0, 22.0 ],
					"text" : "Mute",
					"textcolor" : [ 0.545098039215686, 0.643137254901961, 0.647058823529412, 1.0 ],
					"texton" : "Meow",
					"textoncolor" : [ 1.0, 0.317647058823529, 0.129411764705882, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.3, 0.9, 0.1, 1.0 ],
					"id" : "obj-30",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 520.651515543460846, 180.0, 92.0, 24.0 ],
					"text" : "loadmess 3"
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_angle" : 269.577713564497685,
					"bgfillcolor_autogradient" : 0.0,
					"bgfillcolor_color" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_color1" : [ 0.301961, 0.301961, 0.301961, 1.0 ],
					"bgfillcolor_color2" : [ 0.2, 0.2, 0.2, 1.0 ],
					"bgfillcolor_proportion" : 0.5,
					"bgfillcolor_pt1" : [ 0.504951, 0.278261 ],
					"bgfillcolor_pt2" : [ 0.5, 0.95 ],
					"bgfillcolor_type" : "color",
					"fontname" : "Comic Sans MS Bold",
					"fontsize" : 10.0,
					"id" : "obj-31",
					"items" : [ "no", "input", ",", "input", 1, ",", "input", 2, ",", "input", 3, ",", "input", 4, ",", "input", 5, ",", "input", 6, ",", "input", 7, ",", "input", 8, ",", "inlet" ],
					"maxclass" : "umenu",
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "int", "", "" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 520.651515543460846, 216.0, 89.519431600085227, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 77.126126170158386, 190.754366668371063, 57.923953860998154, 22.0 ],
					"textcolor" : [ 0.12156862745098, 0.576470588235294, 0.090196078431373, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.3, 0.9, 0.1, 1.0 ],
					"id" : "obj-28",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 325.5, 185.639953017234802, 92.0, 24.0 ],
					"text" : "loadmess 2"
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_angle" : 269.577713564497685,
					"bgfillcolor_autogradient" : 0.0,
					"bgfillcolor_color" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_color1" : [ 0.301961, 0.301961, 0.301961, 1.0 ],
					"bgfillcolor_color2" : [ 0.2, 0.2, 0.2, 1.0 ],
					"bgfillcolor_proportion" : 0.5,
					"bgfillcolor_pt1" : [ 0.504951, 0.278261 ],
					"bgfillcolor_pt2" : [ 0.5, 0.95 ],
					"bgfillcolor_type" : "color",
					"fontname" : "Comic Sans MS Bold",
					"fontsize" : 10.0,
					"id" : "obj-29",
					"items" : [ "no", "input", ",", "input", 1, ",", "input", 2, ",", "input", 3, ",", "input", 4, ",", "input", 5, ",", "input", 6, ",", "input", 7, ",", "input", 8, ",", "inlet" ],
					"maxclass" : "umenu",
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "int", "", "" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 325.5, 221.639953017234802, 89.519431600085227, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 77.126126170158386, 312.661137837630008, 61.0, 22.0 ],
					"textcolor" : [ 0.094117647058824, 0.819607843137255, 1.0, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.3, 0.9, 0.1, 1.0 ],
					"id" : "obj-1265",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 87.0, 185.639953017234802, 92.0, 24.0 ],
					"text" : "loadmess 1"
				}

			}
, 			{
				"box" : 				{
					"bgcolor" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_angle" : 269.577713564497685,
					"bgfillcolor_autogradient" : 0.0,
					"bgfillcolor_color" : [ 0.0, 0.0, 0.0, 1.0 ],
					"bgfillcolor_color1" : [ 0.301961, 0.301961, 0.301961, 1.0 ],
					"bgfillcolor_color2" : [ 0.2, 0.2, 0.2, 1.0 ],
					"bgfillcolor_proportion" : 0.5,
					"bgfillcolor_pt1" : [ 0.504951, 0.278261 ],
					"bgfillcolor_pt2" : [ 0.5, 0.95 ],
					"bgfillcolor_type" : "color",
					"fontname" : "Comic Sans MS Bold",
					"fontsize" : 10.0,
					"id" : "obj-1267",
					"items" : [ "no", "input", ",", "input", 1, ",", "input", 2, ",", "input", 3, ",", "input", 4, ",", "input", 5, ",", "input", 6, ",", "input", 7, ",", "input", 8, ",", "inlet" ],
					"maxclass" : "umenu",
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "int", "", "" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 87.0, 221.139953017234802, 89.519431600085227, 22.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 75.588103100657463, 68.367465243889683, 61.0, 22.0 ],
					"textcolor" : [ 1.0, 0.317647058823529, 0.129411764705882, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-27",
					"maxclass" : "newobj",
					"numinlets" : 4,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "signal" ],
					"patching_rect" : [ 35.0, 310.437156248003987, 92.0, 24.0 ],
					"text" : "meowinputs"
				}

			}
, 			{
				"box" : 				{
					"coldcolor" : [ 1.0, 0.317647058823529, 0.129411764705882, 1.0 ],
					"id" : "obj-26",
					"lastchannelcount" : 0,
					"maxclass" : "live.gain~",
					"numinlets" : 2,
					"numoutlets" : 5,
					"outlettype" : [ "signal", "signal", "", "float", "list" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 182.052447527647018, 346.058884134659365, 48.0, 136.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 242.573780953884125, 83.22812713797282, 27.0, 110.0 ],
					"saved_attribute_attributes" : 					{
						"valueof" : 						{
							"parameter_longname" : "live.gain~[6]",
							"parameter_mmax" : 6.0,
							"parameter_mmin" : -70.0,
							"parameter_shortname" : "live.gain~[4]",
							"parameter_type" : 0,
							"parameter_unitstyle" : 4
						}

					}
,
					"varname" : "live.gain~[6]",
					"warmcolor" : [ 0.780392156862745, 0.596078431372549, 0.796078431372549, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-25",
					"lastchannelcount" : 0,
					"maxclass" : "live.gain~",
					"numinlets" : 2,
					"numoutlets" : 5,
					"outlettype" : [ "signal", "signal", "", "float", "list" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 597.115384966135025, 361.062588916375034, 48.0, 136.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 234.978799551725388, 197.754366668371063, 42.0, 117.0 ],
					"saved_attribute_attributes" : 					{
						"valueof" : 						{
							"parameter_longname" : "live.gain~[4]",
							"parameter_mmax" : 6.0,
							"parameter_mmin" : -70.0,
							"parameter_shortname" : "live.gain~[4]",
							"parameter_type" : 0,
							"parameter_unitstyle" : 4
						}

					}
,
					"varname" : "live.gain~[4]"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-24",
					"maxclass" : "newobj",
					"numinlets" : 4,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "signal" ],
					"patching_rect" : [ 268.5, 302.437156248003987, 92.0, 24.0 ],
					"text" : "meowinputs"
				}

			}
, 			{
				"box" : 				{
					"coldcolor" : [ 0.094117647058824, 0.819607843137255, 1.0, 1.0 ],
					"id" : "obj-23",
					"lastchannelcount" : 0,
					"maxclass" : "live.gain~",
					"numinlets" : 2,
					"numoutlets" : 5,
					"outlettype" : [ "signal", "signal", "", "float", "list" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 373.062937438488007, 379.062588916375034, 48.0, 136.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 234.978799551725388, 319.647215439723027, 46.0, 115.0 ],
					"saved_attribute_attributes" : 					{
						"valueof" : 						{
							"parameter_longname" : "live.gain~[5]",
							"parameter_mmax" : 6.0,
							"parameter_mmin" : -70.0,
							"parameter_shortname" : "live.gain~[4]",
							"parameter_type" : 0,
							"parameter_unitstyle" : 4
						}

					}
,
					"varname" : "live.gain~[5]",
					"warmcolor" : [ 0.929411764705882, 0.094117647058824, 1.0, 1.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-19",
					"maxclass" : "newobj",
					"numinlets" : 4,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "signal" ],
					"patching_rect" : [ 473.0, 274.437156248003987, 92.0, 24.0 ],
					"text" : "meowinputs"
				}

			}
, 			{
				"box" : 				{
					"direction" : 0,
					"id" : "obj-109",
					"matrixmode" : 1,
					"maxclass" : "live.grid",
					"numinlets" : 2,
					"numoutlets" : 6,
					"outlettype" : [ "", "", "", "", "", "" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 80.0, 346.058884134659365, 90.552447527647018, 42.286713421344757 ],
					"presentation" : 1,
					"presentation_rect" : [ 141.573780953884125, 92.367465243889683, 99.0, 47.0 ],
					"rows" : 4,
					"saved_attribute_attributes" : 					{
						"stepcolor" : 						{
							"expression" : "themecolor.live_active_automation"
						}
,
						"valueof" : 						{
							"parameter_initial" : [ 3, 16, 4, 0, 17, 0, 1001, 2002, 3003, 4003, 5002, 7000, 7002, 7003, 8000, 9000, 10000, 11001, 12002, 13002, 14003, 15003, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 ],
							"parameter_initial_enable" : 1,
							"parameter_invisible" : 1,
							"parameter_longname" : "live.grid[8]",
							"parameter_shortname" : "live.grid",
							"parameter_type" : 3
						}

					}
,
					"stepcolor" : [ 1.0, 0.345098039215686, 0.298039215686275, 1.0 ],
					"varname" : "live.grid[4]"
				}

			}
, 			{
				"box" : 				{
					"direction" : 0,
					"id" : "obj-99",
					"matrixmode" : 1,
					"maxclass" : "live.grid",
					"numinlets" : 2,
					"numoutlets" : 6,
					"outlettype" : [ "", "", "", "", "", "" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 308.562937438488007, 346.058884134659365, 90.552447527647018, 42.286713421344757 ],
					"presentation" : 1,
					"presentation_rect" : [ 145.573780953884125, 333.647215439723027, 95.0, 47.345682877760623 ],
					"rows" : 4,
					"saved_attribute_attributes" : 					{
						"stepcolor" : 						{
							"expression" : "themecolor.theme_color"
						}
,
						"valueof" : 						{
							"parameter_initial" : [ 3, 16, 4, 0, 17, 0, 1001, 2002, 3003, 4003, 5002, 7000, 7002, 7003, 8000, 9000, 10000, 11001, 12002, 13002, 14003, 15003, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 ],
							"parameter_initial_enable" : 1,
							"parameter_invisible" : 1,
							"parameter_longname" : "live.grid[7]",
							"parameter_shortname" : "live.grid",
							"parameter_type" : 3
						}

					}
,
					"stepcolor" : [ 0.262745, 0.462745, 0.847059, 1.0 ],
					"varname" : "live.grid[3]"
				}

			}
, 			{
				"box" : 				{
					"direction" : 0,
					"id" : "obj-94",
					"matrixmode" : 1,
					"maxclass" : "live.grid",
					"numinlets" : 2,
					"numoutlets" : 6,
					"outlettype" : [ "", "", "", "", "", "" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 488.0, 313.216882407665253, 90.552447527647018, 42.286713421344757 ],
					"presentation" : 1,
					"presentation_rect" : [ 145.573780953884125, 210.661137837630008, 95.0, 44.0 ],
					"rows" : 4,
					"saved_attribute_attributes" : 					{
						"stepcolor" : 						{
							"expression" : "themecolor.live_macro_assignment"
						}
,
						"valueof" : 						{
							"parameter_initial" : [ 3, 16, 4, 0, 17, 0, 1001, 2002, 3003, 4003, 5002, 7000, 7002, 7003, 8000, 9000, 10000, 11001, 12002, 13002, 14003, 15003, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 ],
							"parameter_initial_enable" : 1,
							"parameter_invisible" : 1,
							"parameter_longname" : "live.grid[6]",
							"parameter_shortname" : "live.grid",
							"parameter_type" : 3
						}

					}
,
					"stepcolor" : [ 0.0, 0.854901960784314, 0.282352941176471, 1.0 ],
					"varname" : "live.grid[2]"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-90",
					"maxclass" : "comment",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 35.0, 505.859795795037144, 150.0, 22.0 ],
					"text" : "VioMeow"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-89",
					"maxclass" : "comment",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 273.5, 505.859795795037144, 150.0, 22.0 ],
					"text" : "ContraMeow"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-88",
					"maxclass" : "comment",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 473.0, 505.859795795037144, 150.0, 22.0 ],
					"text" : "CelMeow"
				}

			}
 ],
		"lines" : [ 			{
				"patchline" : 				{
					"destination" : [ "obj-1267", 0 ],
					"source" : [ "obj-1265", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-27", 2 ],
					"source" : [ "obj-1267", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-25", 0 ],
					"order" : 0,
					"source" : [ "obj-19", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-8", 0 ],
					"source" : [ "obj-19", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-9", 0 ],
					"order" : 1,
					"source" : [ "obj-19", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-94", 0 ],
					"source" : [ "obj-19", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-23", 0 ],
					"order" : 0,
					"source" : [ "obj-24", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-5", 0 ],
					"source" : [ "obj-24", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-9", 0 ],
					"order" : 1,
					"source" : [ "obj-24", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-99", 0 ],
					"source" : [ "obj-24", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 0 ],
					"source" : [ "obj-27", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-109", 0 ],
					"source" : [ "obj-27", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-26", 0 ],
					"order" : 0,
					"source" : [ "obj-27", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-9", 0 ],
					"order" : 1,
					"source" : [ "obj-27", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-29", 0 ],
					"source" : [ "obj-28", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-24", 2 ],
					"source" : [ "obj-29", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-14", 0 ],
					"source" : [ "obj-3", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-31", 0 ],
					"source" : [ "obj-30", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-19", 2 ],
					"source" : [ "obj-31", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-27", 1 ],
					"order" : 0,
					"source" : [ "obj-32", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-27", 0 ],
					"order" : 1,
					"source" : [ "obj-32", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-24", 1 ],
					"order" : 0,
					"source" : [ "obj-33", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-24", 0 ],
					"order" : 1,
					"source" : [ "obj-33", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-19", 1 ],
					"order" : 0,
					"source" : [ "obj-34", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-19", 0 ],
					"order" : 1,
					"source" : [ "obj-34", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-32", 0 ],
					"order" : 2,
					"source" : [ "obj-35", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-33", 0 ],
					"order" : 1,
					"source" : [ "obj-35", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-34", 0 ],
					"order" : 0,
					"source" : [ "obj-35", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-4", 1 ],
					"source" : [ "obj-6", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-4", 0 ],
					"source" : [ "obj-6", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-19", 3 ],
					"order" : 0,
					"source" : [ "obj-7", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-24", 3 ],
					"order" : 1,
					"source" : [ "obj-7", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-27", 3 ],
					"order" : 2,
					"source" : [ "obj-7", 0 ]
				}

			}
 ],
		"parameters" : 		{
			"obj-109" : [ "live.grid[8]", "live.grid", 0 ],
			"obj-23" : [ "live.gain~[5]", "live.gain~[4]", 0 ],
			"obj-25" : [ "live.gain~[4]", "live.gain~[4]", 0 ],
			"obj-26" : [ "live.gain~[6]", "live.gain~[4]", 0 ],
			"obj-3" : [ "live.drop", "live.drop", 0 ],
			"obj-6" : [ "live.gain~", "live.gain~", 0 ],
			"obj-94" : [ "live.grid[6]", "live.grid", 0 ],
			"obj-99" : [ "live.grid[7]", "live.grid", 0 ],
			"parameterbanks" : 			{
				"0" : 				{
					"index" : 0,
					"name" : "",
					"parameters" : [ "-", "-", "-", "-", "-", "-", "-", "-" ]
				}

			}
,
			"inherited_shortname" : 1
		}
,
		"dependency_cache" : [ 			{
				"name" : "FileIO.maxpat",
				"bootpath" : "~/vampnet/unloop/max",
				"patcherrelativepath" : ".",
				"type" : "JSON",
				"implicit" : 1
			}
, 			{
				"name" : "black-cat-playing-a-contrabass.png",
				"bootpath" : "~/vampnet/unloop/max/media",
				"patcherrelativepath" : "./media",
				"type" : "PNG",
				"implicit" : 1
			}
, 			{
				"name" : "black-cat-playing-a-violin.png",
				"bootpath" : "~/vampnet/unloop/max/media",
				"patcherrelativepath" : "./media",
				"type" : "PNG",
				"implicit" : 1
			}
, 			{
				"name" : "black-cat-playing-an-instrument.png",
				"bootpath" : "~/vampnet/unloop/max/media",
				"patcherrelativepath" : "./media",
				"type" : "PNG",
				"implicit" : 1
			}
, 			{
				"name" : "meowinputs.maxpat",
				"bootpath" : "~/vampnet/unloop/max",
				"patcherrelativepath" : ".",
				"type" : "JSON",
				"implicit" : 1
			}
 ],
		"autosave" : 0,
		"styles" : [ 			{
				"name" : "vi_+",
				"default" : 				{
					"accentcolor" : [ 0.819607843137255, 0.341176470588235, 0.862745098039216, 1.0 ],
					"bgcolor" : [ 0.231372549019608, 0.556862745098039, 0.494117647058824, 1.0 ],
					"bgfillcolor" : 					{
						"angle" : 270.0,
						"color" : [ 0.764705882352941, 0.435294117647059, 0.850980392156863, 1.0 ],
						"color1" : [ 0.031372549019608, 0.125490196078431, 0.211764705882353, 1.0 ],
						"color2" : [ 0.263682, 0.004541, 0.038797, 1.0 ],
						"proportion" : 0.39,
						"pt1" : [ 0.504951, 0.278261 ],
						"pt2" : [ 0.5, 0.95 ],
						"type" : "color"
					}
,
					"color" : [ 0.592156862745098, 0.325490196078431, 0.325490196078431, 1.0 ],
					"editing_bgcolor" : [ 0.949019607843137, 0.992156862745098, 1.0, 1.0 ],
					"elementcolor" : [ 0.647058823529412, 0.796078431372549, 0.72156862745098, 1.0 ],
					"fontname" : [ "PT Mono" ],
					"fontsize" : [ 14.0 ],
					"locked_bgcolor" : [ 0.956862745098039, 0.964705882352941, 0.886274509803922, 1.0 ],
					"patchlinecolor" : [ 0.870588235294118, 0.843137254901961, 0.843137254901961, 0.9 ],
					"selectioncolor" : [ 0.298039215686275, 0.313725490196078, 0.113725490196078, 1.0 ],
					"stripecolor" : [ 0.203921568627451, 0.203921568627451, 0.203921568627451, 1.0 ]
				}
,
				"parentstyle" : "velvet",
				"multi" : 0
			}
 ],
		"default_bgcolor" : [ 0.752941176470588, 1.0, 0.952941176470588, 1.0 ]
	}

}
