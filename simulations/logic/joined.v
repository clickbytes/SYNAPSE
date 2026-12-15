// Fixed geometry. Both producers send exactly one tile, then stop.
module joined #(parameter R=4, B=64)(
    input wire clk,reset,in_valid,act_valid,allow_issue,sink,
    input wire [8*B-1:0] chunk,
    output wire [4095:0] vector_out,
    output wire in_ready,act_ready,wr_bank,rd_bank,wr_part,rd_half,
    output wire [2:0] wr_lane,rd_lane,
    output wire capture,issue,complete,consume,
    output wire [11:0] move
);
    wire weights,activations;
    reg occupied;
    reg [11:0] flight;
    assign issue = !reset && occupied && activations && allow_issue && move[0];
    assign consume = issue;
    wire slot_ready = !occupied || issue;
    assign capture = weights && slot_ready;
    assign complete = flight[11] && sink && !reset;
    vector_store #(.R(R),.B(B)) vectors(
        .clk(clk),.reset(reset),.chunk(chunk),.vector_out(vector_out),
        .in_valid(act_valid),.in_ready(act_ready),.out_ready(consume),.out_valid(activations));
    row_control #(.ROWS(R)) banks(
        .clk(clk),.reset(reset),.eight(1'b0),.in_valid(in_valid),.out_ready(slot_ready),
        .in_ready(in_ready),.out_valid(weights),.wr_bank(wr_bank),.rd_bank(rd_bank),
        .wr_lane(wr_lane),.rd_lane(rd_lane),.wr_part(wr_part),.rd_half(rd_half));
    stage_enable #(.STYLE(1)) control(.valid(flight),.sink(sink),.move(move));
    integer i;
    always @(posedge clk) begin
        if(reset) begin
            occupied<=0;
            flight<=0;
        end else begin
            if(slot_ready) occupied<=weights;
            if(move[0]) flight[0]<=issue;
            for(i=1;i<12;i=i+1)
                if(move[i]) flight[i]<=flight[i-1];
        end
    end
endmodule
