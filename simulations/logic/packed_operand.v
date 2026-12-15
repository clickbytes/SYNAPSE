// Resident GGUF block, little endian. Width is either one or sixteen.
// In aligned mode the four low index bits are ignored.
module packed_operand #(
    parameter integer SIX = 0,
    parameter integer LANES = 1
)(
    input wire [(SIX ? 1680 : 1152)-1:0] data,
    input wire [7:0] index,
    output wire [14*LANES-1:0] products,
    output wire [5:0] minimum
);
    wire [7:0] base = LANES == 1 ? index : {index[7:4],4'b0};
    genvar j;
    generate if (SIX) begin : q6
        wire signed [7:0] scale = data[1536+8*base[7:4] +: 8];
        wire [1535:0] codes;
        for (j=0; j<256; j=j+1) begin : reorder
            localparam LO = 8*(64*(j/128)+j%64)+4*((j/64)%2);
            localparam HI = 8*(128+32*(j/128)+j%32)+2*((j/32)%4);
            assign codes[j*6 +: 6] = {~data[HI+1],data[HI],data[LO +: 4]};
        end
        // Select rows of aligned codes directly, avoiding a variable multiply by six.
        wire [255:0] plane [5:0];
        genvar b,k;
        for (b=0;b<6;b=b+1) begin : bitplane
            for (k=0;k<256;k=k+1) assign plane[b][k]=codes[6*k+b];
        end
        for (j=0; j<LANES; j=j+1) begin : lane
            wire signed [5:0] code;
            for (b=0;b<6;b=b+1) assign code[b]=plane[b][base | j];
            assign products[14*j +: 14] = code * scale;
        end
        assign minimum=0;
    end else begin : q4
        wire [7:0] low_scale=data[32+8*base[6:5] +: 8];
        wire [7:0] low_min=data[64+8*base[6:5] +: 8];
        wire [7:0] extra=data[96+8*base[6:5] +: 8];
        wire [5:0] scale=base[7] ? {low_scale[7:6],extra[3:0]} : low_scale[5:0];
        assign minimum=base[7] ? {low_min[7:6],extra[7:4]} : low_min[5:0];
        for(j=0;j<LANES;j=j+1) begin : lane
            wire [7:0] idx=base | j;
            wire [3:0] code=data[128+{idx[7:6],idx[4:0],idx[5],2'b00} +: 4];
            assign products[14*j +: 14]=code*scale;
        end
    end endgenerate
endmodule
