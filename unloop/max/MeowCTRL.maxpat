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
		"rect" : [ 67.0, 471.0, 202.0, 305.0 ],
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
					"id" : "obj-15",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 2,
					"outlettype" : [ "", "" ],
					"patcher" : 					{
						"fileversion" : 1,
						"appversion" : 						{
							"major" : 8,
							"minor" : 5,
							"revision" : 7,
							"architecture" : "x64",
							"modernui" : 1
						}
,
						"classnamespace" : "box",
						"rect" : [ 714.0, 228.0, 911.0, 795.0 ],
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
						"boxes" : [ 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"format" : 6,
									"id" : "obj-116",
									"maxclass" : "flonum",
									"numinlets" : 1,
									"numoutlets" : 2,
									"outlettype" : [ "", "bang" ],
									"parameter_enable" : 0,
									"patching_rect" : [ 50.0, 164.0, 50.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 63.743166714906693, 709.142888844013214, 50.0, 23.0 ]
								}

							}
, 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"id" : "obj-127",
									"maxclass" : "message",
									"numinlets" : 2,
									"numoutlets" : 1,
									"outlettype" : [ "" ],
									"patching_rect" : [ 50.0, 100.0, 59.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 63.743166714906693, 644.571457386016846, 59.0, 23.0 ],
									"text" : "$1 2000"
								}

							}
, 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"id" : "obj-135",
									"maxclass" : "message",
									"numinlets" : 2,
									"numoutlets" : 1,
									"outlettype" : [ "" ],
									"patching_rect" : [ 120.0, 204.0, 62.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 133.457455545663834, 784.000035047531128, 62.0, 23.0 ],
									"text" : "alpha $1"
								}

							}
, 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"id" : "obj-145",
									"maxclass" : "newobj",
									"numinlets" : 2,
									"numoutlets" : 1,
									"outlettype" : [ "float" ],
									"patching_rect" : [ 120.0, 164.0, 34.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 133.457455545663834, 744.000033259391785, 34.0, 23.0 ],
									"text" : "!- 1."
								}

							}
, 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"id" : "obj-150",
									"maxclass" : "message",
									"numinlets" : 2,
									"numoutlets" : 1,
									"outlettype" : [ "" ],
									"patching_rect" : [ 50.0, 204.0, 62.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 63.743166714906693, 784.000035047531128, 62.0, 23.0 ],
									"text" : "alpha $1"
								}

							}
, 							{
								"box" : 								{
									"fontname" : "Arial",
									"fontsize" : 13.0,
									"id" : "obj-155",
									"maxclass" : "newobj",
									"numinlets" : 3,
									"numoutlets" : 2,
									"outlettype" : [ "", "bang" ],
									"patching_rect" : [ 50.0, 133.0, 46.0, 23.0 ],
									"presentation" : 1,
									"presentation_rect" : [ 63.743166714906693, 678.285744607448578, 46.0, 23.0 ],
									"text" : "line 0."
								}

							}
, 							{
								"box" : 								{
									"comment" : "",
									"id" : "obj-12",
									"index" : 1,
									"maxclass" : "inlet",
									"numinlets" : 0,
									"numoutlets" : 1,
									"outlettype" : [ "int" ],
									"patching_rect" : [ 50.0, 40.0, 30.0, 30.0 ]
								}

							}
, 							{
								"box" : 								{
									"comment" : "",
									"id" : "obj-13",
									"index" : 1,
									"maxclass" : "outlet",
									"numinlets" : 1,
									"numoutlets" : 0,
									"patching_rect" : [ 50.0, 287.0, 30.0, 30.0 ]
								}

							}
, 							{
								"box" : 								{
									"comment" : "",
									"id" : "obj-14",
									"index" : 2,
									"maxclass" : "outlet",
									"numinlets" : 1,
									"numoutlets" : 0,
									"patching_rect" : [ 120.0, 287.0, 30.0, 30.0 ]
								}

							}
 ],
						"lines" : [ 							{
								"patchline" : 								{
									"destination" : [ "obj-145", 0 ],
									"order" : 0,
									"source" : [ "obj-116", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-150", 0 ],
									"midpoints" : [ 59.5, 176.5, 59.5, 176.5 ],
									"order" : 1,
									"source" : [ "obj-116", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-127", 0 ],
									"source" : [ "obj-12", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-155", 0 ],
									"source" : [ "obj-127", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-14", 0 ],
									"source" : [ "obj-135", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-135", 0 ],
									"source" : [ "obj-145", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-13", 0 ],
									"source" : [ "obj-150", 0 ]
								}

							}
, 							{
								"patchline" : 								{
									"destination" : [ "obj-116", 0 ],
									"source" : [ "obj-155", 0 ]
								}

							}
 ],
						"styles" : [ 							{
								"name" : "vi_+",
								"default" : 								{
									"accentcolor" : [ 0.819607843137255, 0.341176470588235, 0.862745098039216, 1.0 ],
									"bgcolor" : [ 0.231372549019608, 0.556862745098039, 0.494117647058824, 1.0 ],
									"bgfillcolor" : 									{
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
 ]
					}
,
					"patching_rect" : [ 48.0, 107.0, 134.0, 24.0 ],
					"saved_object_attributes" : 					{
						"description" : "",
						"digest" : "",
						"fontname" : "PT Mono",
						"fontsize" : 14.0,
						"globalpatchername" : "",
						"style" : "vi_+",
						"tags" : ""
					}
,
					"text" : "p MeowGenStatus"
				}

			}
, 			{
				"box" : 				{
					"autofit" : 1,
					"forceaspect" : 1,
					"id" : "obj-2",
					"maxclass" : "fpic",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "jit_matrix" ],
					"patching_rect" : [ 48.0, 148.0, 112.0, 112.0 ],
					"pic" : "emoji-mashup-3.png",
					"presentation" : 1,
					"presentation_rect" : [ 54.0, 295.0, 213.0, 213.0 ]
				}

			}
, 			{
				"box" : 				{
					"alpha" : 0.0,
					"autofit" : 1,
					"forceaspect" : 1,
					"id" : "obj-1",
					"maxclass" : "fpic",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "jit_matrix" ],
					"patching_rect" : [ 48.0, 148.0, 112.0, 112.0 ],
					"pic" : "/Users/weiluge/Desktop/COMP-L/CATINBLACK-/Catinloop-APP/media/emoji-mashup-2.png",
					"presentation" : 1,
					"presentation_rect" : [ 54.0, 296.0, 213.0, 213.0 ]
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-169",
					"maxclass" : "toggle",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "int" ],
					"parameter_enable" : 1,
					"patching_rect" : [ 48.0, 68.0, 24.0, 24.0 ],
					"presentation" : 1,
					"presentation_rect" : [ 78.743166714906693, 619.000027000904083, 24.0, 24.0 ],
					"saved_attribute_attributes" : 					{
						"valueof" : 						{
							"parameter_initial" : [ 0 ],
							"parameter_initial_enable" : 1,
							"parameter_invisible" : 1,
							"parameter_longname" : "toggle[4]",
							"parameter_mmax" : 1.0,
							"parameter_shortname" : "toggle",
							"parameter_type" : 3
						}

					}
,
					"varname" : "toggle[1]"
				}

			}
 ],
		"lines" : [ 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 0 ],
					"source" : [ "obj-15", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-2", 0 ],
					"source" : [ "obj-15", 1 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-15", 0 ],
					"source" : [ "obj-169", 0 ]
				}

			}
 ],
		"parameters" : 		{
			"obj-169" : [ "toggle[4]", "toggle", 0 ],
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
				"name" : "emoji-mashup-2.png",
				"bootpath" : "~/Desktop/COMP-L/CATINBLACK-/Catinloop-APP/media",
				"patcherrelativepath" : "../../../../../Desktop/COMP-L/CATINBLACK-/Catinloop-APP/media",
				"type" : "PNG",
				"implicit" : 1
			}
, 			{
				"name" : "emoji-mashup-3.png",
				"bootpath" : "~/vampnet/catinloop/max/catinloopAPP/media",
				"patcherrelativepath" : "../media",
				"type" : "PNG",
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
