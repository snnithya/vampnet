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
		"rect" : [ 447.0, 169.0, 834.0, 867.0 ],
		"bglocked" : 0,
		"openinpresentation" : 0,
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
					"comment" : "",
					"id" : "obj-1",
					"index" : 1,
					"maxclass" : "inlet",
					"numinlets" : 0,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 177.35290116071701, 31.0, 30.0, 30.0 ]
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.8, 0.0, 0.6, 1.0 ],
					"id" : "obj-558",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 599.870956122875214, 789.39999395608902, 227.0, 24.0 ],
					"text" : "s #0-to-dreams-duplicate"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-337",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "" ],
					"patching_rect" : [ 199.35290116071701, 134.399976253509521, 109.0, 24.0 ],
					"text" : "combine #0"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-509",
					"linecount" : 3,
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 513.499969184398651, 708.89999395608902, 68.0, 56.0 ],
					"text" : "1175-loaded-from-file"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-463",
					"maxclass" : "newobj",
					"numinlets" : 3,
					"numoutlets" : 3,
					"outlettype" : [ "bang", "bang", "" ],
					"patching_rect" : [ 336.292868137359619, 600.40002316236496, 67.0, 24.0 ],
					"text" : "sel 0 1"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-458",
					"linecount" : 5,
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 219.35290116071701, 693.89999395608902, 269.0, 87.0 ],
					"text" : "\"MacintoshHD:/Users/weiluge/Desktop/COMP-L/CATINBLACK-/bass-cla-cat/Bass Clarinet Sustained Pulse Samples/05 B Cl Sustained Pulse.wav\""
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-432",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 219.35290116071701, 802.89999395608902, 202.0, 24.0 ],
					"text" : "print WRONG_SAMPLE_RATE"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-388",
					"maxclass" : "newobj",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "int" ],
					"patching_rect" : [ 336.292868137359619, 559.066688597202301, 29.5, 24.0 ],
					"text" : "=="
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.2, 0.0, 0.8, 1.0 ],
					"id" : "obj-387",
					"maxclass" : "newobj",
					"numinlets" : 0,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 419.639972567558289, 526.066686868667603, 84.0, 24.0 ],
					"text" : "r #0-sr"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-326",
					"maxclass" : "number",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "bang" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 336.292868137359619, 501.066686868667603, 50.0, 24.0 ]
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.2, 0.0, 0.8, 1.0 ],
					"id" : "obj-256",
					"maxclass" : "newobj",
					"numinlets" : 0,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 231.85290116071701, 67.0, 260.0, 24.0 ],
					"text" : "r #0-io-load-from-input-file"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-252",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "bang" ],
					"patching_rect" : [ 393.35290116071701, 394.269533574581146, 50.0, 24.0 ],
					"text" : "t s b"
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.8, 0.0, 0.6, 1.0 ],
					"id" : "obj-251",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 407.167868137359619, 495.39999395608902, 176.0, 24.0 ],
					"text" : "s #0-looplength_ms"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-250",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "" ],
					"patching_rect" : [ 281.35290116071701, 281.39999395608902, 50.0, 24.0 ],
					"text" : "t s s"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-249",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 9,
					"outlettype" : [ "float", "list", "float", "float", "float", "float", "float", "", "int" ],
					"patching_rect" : [ 336.292868137359619, 463.39999395608902, 113.5, 24.0 ],
					"text" : "info~"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-248",
					"linecount" : 2,
					"maxclass" : "comment",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 407.167868137359619, 245.39999395608902, 150.0, 38.0 ],
					"text" : "LOAD INPUT LOOP FROM FILE"
				}

			}
, 			{
				"box" : 				{
					"color" : [ 0.8, 0.0, 0.6, 1.0 ],
					"id" : "obj-246",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 0,
					"patching_rect" : [ 513.499969184398651, 821.80322790145874, 235.0, 24.0 ],
					"text" : "s #0-to-loopbuf-duplicate"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-245",
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 393.35290116071701, 352.400004923343658, 185.0, 24.0 ],
					"text" : "1175-loaded-from-file"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-243",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "" ],
					"patching_rect" : [ 199.35290116071701, 205.39999395608902, 50.0, 24.0 ],
					"text" : "t s s"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-242",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 199.35290116071701, 234.39999395608902, 101.0, 24.0 ],
					"text" : "prepend set"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-241",
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 199.35290116071701, 168.39999395608902, 168.0, 24.0 ],
					"text" : "$1-loaded-from-file"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-239",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 3,
					"outlettype" : [ "", "", "bang" ],
					"patching_rect" : [ 177.35290116071701, 106.400001585483551, 67.0, 24.0 ],
					"text" : "t s s b"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-233",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 177.35290116071701, 281.39999395608902, 134.0, 24.0 ],
					"text" : "prepend replace"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-229",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "float", "bang" ],
					"patching_rect" : [ 177.35290116071701, 317.200004458427429, 252.0, 24.0 ],
					"text" : "buffer~ #0-loaded-from-file"
				}

			}
 ],
		"lines" : [ 			{
				"patchline" : 				{
					"destination" : [ "obj-239", 0 ],
					"source" : [ "obj-1", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-245", 0 ],
					"source" : [ "obj-229", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-229", 0 ],
					"source" : [ "obj-233", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-233", 0 ],
					"source" : [ "obj-239", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-337", 0 ],
					"source" : [ "obj-239", 2 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-458", 1 ],
					"midpoints" : [ 210.85290116071701, 132.0, 186.0, 132.0, 186.0, 249.0, 162.0, 249.0, 162.0, 678.0, 478.85290116071701, 678.0 ],
					"source" : [ "obj-239", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-243", 0 ],
					"source" : [ "obj-241", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-250", 0 ],
					"source" : [ "obj-242", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-242", 0 ],
					"source" : [ "obj-243", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-245", 1 ],
					"midpoints" : [ 239.85290116071701, 231.0, 402.0, 231.0, 402.0, 303.0, 568.85290116071701, 303.0 ],
					"source" : [ "obj-243", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-252", 0 ],
					"source" : [ "obj-245", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-251", 0 ],
					"source" : [ "obj-249", 6 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-326", 0 ],
					"source" : [ "obj-249", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-229", 0 ],
					"source" : [ "obj-250", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-249", 0 ],
					"midpoints" : [ 321.85290116071701, 306.0, 345.0, 306.0, 345.0, 300.0, 423.0, 300.0, 423.0, 348.0, 378.0, 348.0, 378.0, 450.0, 345.792868137359619, 450.0 ],
					"source" : [ "obj-250", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-249", 0 ],
					"source" : [ "obj-252", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-509", 1 ],
					"midpoints" : [ 402.85290116071701, 444.0, 576.0, 444.0, 576.0, 693.0, 571.999969184398651, 693.0 ],
					"source" : [ "obj-252", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-239", 0 ],
					"source" : [ "obj-256", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-388", 0 ],
					"source" : [ "obj-326", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-241", 0 ],
					"source" : [ "obj-337", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-388", 1 ],
					"source" : [ "obj-387", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-463", 0 ],
					"source" : [ "obj-388", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-432", 0 ],
					"source" : [ "obj-458", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-458", 0 ],
					"midpoints" : [ 345.792868137359619, 678.0, 228.85290116071701, 678.0 ],
					"source" : [ "obj-463", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-509", 0 ],
					"midpoints" : [ 369.792868137359619, 678.0, 522.999969184398651, 678.0 ],
					"source" : [ "obj-463", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-246", 0 ],
					"source" : [ "obj-509", 0 ]
				}

			}
 ],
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
