// Only enable generation. The four accumulator stages advance together.
module stage_enable #(parameter STYLE=0)(
    input wire [11:0] valid,
    input wire sink,
    output wire [11:0] move
);
    wire advance = sink | ~valid[11];
    assign move[11:8] = {4{advance}};
    genvar i;
    generate for (i=0;i<8;i=i+1) begin: stage
        if (STYLE == 0) assign move[i] = advance;
        else if (STYLE == 1) assign move[i] = move[i+1] | ~valid[i];
        else assign move[i] = |{advance, ~valid[7:i]};
    end endgenerate
endmodule
